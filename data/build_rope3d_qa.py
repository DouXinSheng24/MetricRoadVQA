#!/usr/bin/env python
"""Build the roadside metric-spatial-reasoning VQA dataset from Rope3D 3D GT.

Formats: judge(Yes/No: existence/relative_depth/size_compare)->T1;
  mcq(class/relative_direction/orientation-E·M/distance-bucket-E·M/F)->T1;
  open(distance-H/bearing/bev/orientation-H/counting)->T2(counting T1); text(description)->T3.
Difficulty (disjoint E/M/H): KITTI(h/occ/trunc) for A; distance(<30/30-60/>60, occ bump) for C/E/B/F/G.
Anti-shortcut: Set-of-Mark numbered markers on image + opaque "object N" with RANDOM ids (no coords in text).
Sizing: draw candidates from MANY images (few QA/image -> diversity), then per-split GLOBAL sampling to a
TARGET with per-(subtype,difficulty) quotas + per-cell answer-label balance. Answerability filter drops
extreme (tiny/very-far) target objects. Marked images rendered only for SELECTED images.

Usage: python data/build_rope3d_qa.py [--train-imgs 12000 --val-imgs 4676 --target-train 45000 --target-test 8000]
"""
import os, glob, json, math, random, argparse, collections
from PIL import Image, ImageDraw, ImageFont

from pathlib import Path
ROPE = os.environ.get("ROPE3D_ROOT", str(Path(__file__).resolve().parents[1] / "external" / "Rope3D"))
LABD = os.path.join(ROPE, "label_2")
REPO = str(Path(__file__).resolve().parents[1])
IMAGE_POOL = os.environ.get("METRICROAD_IMAGE_POOL", os.path.join(REPO, "external", "images"))
IMG_REL = {"train": os.path.join(IMAGE_POOL, "train_img"), "val": os.path.join(IMAGE_POOL, "val_img")}

VEH = {"car", "van", "truck", "bus"}
ORIENTED = VEH | {"motorcyclist", "cyclist", "tricyclist", "pedestrian", "bicycle"}
ALL_CLS = ["car", "van", "truck", "bus", "pedestrian", "cyclist", "motorcyclist", "tricyclist", "barrier", "trafficcone"]
PROBE = ["pedestrian", "truck", "bus", "motorcyclist", "cyclist", "trafficcone", "van"]
ORD = ["easy", "mid", "hard"]
BUCKETS = ["0-20 m", "20-40 m", "40-60 m", "60-80 m", ">80 m"]
DIRS = ["left", "right", "front", "behind"]
MCQ_SUFFIX = " Please select the correct answer from the following options: "
YN_SUFFIX = " Answer Yes or No."
MIN_BH, MAX_D = 12, 120          # answerability: bbox height >=12px and distance <=120m

T = {
 "existence": ["Is there any {c} in the scene?"], "counting": ["How many vehicles are within {r} m of the camera?"],
 "class": ["What is the category of {o}?"], "distance_open": ["How far (in meters) is {o} from the camera?"],
 "distance_mcq": ["Roughly how far is {o} from the camera?"], "bearing_open": ["At what bearing angle (degrees, 0=ahead, +=right) is {o}?"],
 "bev_location": ["What is the ground-plane position (x lateral, z forward, meters) of {o}?"],
 "relative_depth": ["Is {a} closer to the camera than {b}?"], "size_compare": ["Is {a} larger in 3D size than {b}?"],
 "relative_direction": ["Relative to {b}, where is {a}?"], "orientation_open": ["What is the heading angle (rotation_y, degrees) of {o}?"],
 "orientation_mcq": ["Which direction is {o} facing?"], "reason_closest": ["Among {lst}, which is closest to the camera?"],
 "reason_range": ["Among vehicles within 30 m of the camera, which is the closest?"],
 "reason_oncoming": ["Among vehicles facing toward the camera, which one is the nearest?"], "description": ["Describe {o}."],
}
_TPL_FILE = os.path.join(REPO, "data", "qa_templates.json")   # LLM-paraphrased banks (Codex), override built-in
if os.path.exists(_TPL_FILE):
    try:
        for _k, _v in json.load(open(_TPL_FILE)).items():
            if _k in T and isinstance(_v, list) and _v: T[_k] = _v
    except Exception as _e: print("WARN: templates load failed:", _e)
def tmpl(key, **kw): return random.choice(T[key]).format(**kw)

def parse(p):
    out = []
    for ln in open(p):
        t = ln.split()
        if len(t) < 15: continue
        try:
            out.append(dict(cls=t[0].lower(), trunc=int(float(t[1])), occ=int(float(t[2])),
                bbox=[float(x) for x in t[4:8]], dim=[float(x) for x in t[8:11]],
                loc=[float(x) for x in t[11:14]], ry=float(t[14])))
        except Exception: continue
    return out

def geom(o):
    x, y, z = o["loc"]; h, w, l = o["dim"]
    o["d3"] = math.sqrt(x*x + y*y + z*z); o["bear"] = math.degrees(math.atan2(x, z))
    hx, hz = math.cos(o["ry"]), -math.sin(o["ry"])
    o["face4"] = ("away" if hz > 0 else "toward") if abs(hz) >= abs(hx) else ("right" if hx > 0 else "left")
    o["face"] = {"away": "facing away from the camera", "toward": "facing toward the camera",
                 "right": "facing right", "left": "facing left"}[o["face4"]]
    o["vol"] = h * w * l; o["bh"] = o["bbox"][3] - o["bbox"][1]

def kitti_level(o):
    if o["bh"] >= 40 and o["occ"] == 0 and o["trunc"] == 0: return "easy"
    if o["bh"] >= 25 and o["occ"] <= 1 and o["trunc"] <= 1: return "mid"
    return "hard"
def dist_level(o):
    d = o["d3"]; lv = "easy" if d < 30 else ("mid" if d < 60 else "hard")
    if o["occ"] >= 1: lv = ORD[min(ORD.index(lv) + 1, 2)]
    return lv
def bucket(d):
    for e, lb in zip([20, 40, 60, 80], BUCKETS):
        if d < e: return lb
    return BUCKETS[-1]
def mcq(correct, distractors, k=4):
    opts = [correct]
    for d in distractors:
        if d not in opts and len(opts) < k: opts.append(d)
    random.shuffle(opts); letters = "ABCDEFG"
    return MCQ_SUFFIX + " ".join("%s. %s" % (letters[i], o) for i, o in enumerate(opts)), letters[opts.index(correct)], opts

def box(o): return [int(v) for v in o["bbox"]]
def boxs(o): return "[%d,%d,%d,%d]" % tuple(box(o))
def ref(o): return "object %d" % o["id"]
def shortref(o): return "object %d" % o["id"]

_FONT = None
def _font():
    global _FONT
    if _FONT is None:
        try: _FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
        except Exception: _FONT = ImageFont.load_default()
    return _FONT
def render_marked(src_path, objs, dst_path):
    if os.path.exists(dst_path): return
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    im = Image.open(src_path).convert("RGB"); dr = ImageDraw.Draw(im); f = _font()
    for o in objs:
        x1, y1, x2, y2 = box(o); dr.rectangle([x1, y1, x2, y2], outline=(255, 40, 40), width=3)
        tag = str(o["id"]); tw = 14 * len(tag) + 6; ly = max(0, y1 - 26)
        dr.rectangle([x1, ly, x1 + tw, ly + 26], fill=(255, 40, 40)); dr.text((x1 + 3, ly + 1), tag, fill=(255, 255, 255), font=f)
    im.save(dst_path, quality=88)

def prep(objs):
    objs = [o for o in objs if o["dim"][2] > 0 and o["loc"][2] > 0]
    if len(objs) < 2: return None
    for o in objs: geom(o)
    objs.sort(key=lambda o: o["d3"])
    ids = list(range(1, len(objs) + 1)); random.shuffle(ids)
    for o, k in zip(objs, ids): o["id"] = k          # RANDOM ids: number leaks no distance order
    return objs

def cat_group_table(sub, fmt):
    """New 3-category taxonomy: (category, group, table). Distance/Orient are dual-format."""
    if sub in ("existence", "counting", "class"): return ("Perception", "recognition", "T1")
    if sub == "relative_direction": return ("Perception", "spatial", "T1")
    if sub == "reasoning": return ("Perception", "reasoning", "T1")
    if sub == "orientation": return ("Perception", "spatial", "T1") if fmt == "mcq" else ("Metric", "precise", "T2b")
    if sub in ("relative_depth", "size_compare"): return ("Metric", "coarse", "T2a")
    if sub == "distance": return ("Metric", "coarse", "T2a") if fmt == "mcq" else ("Metric", "precise", "T2b")
    if sub in ("bearing", "bev_location"): return ("Metric", "precise", "T2b")
    if sub == "description": return ("Description", "description", "T3")
    return ("Other", "other", "T?")

def gen_image(objs, img, split, qid):
    present = set(o["cls"] for o in objs)
    ans = [o for o in objs if o["bh"] >= MIN_BH and o["d3"] <= MAX_D]          # answerable targets
    elig = [o for o in ans if o["trunc"] != 2]                                # + extent-reliable (size/dist/bev)
    qs = []
    def add(dim, sub, fmt, table, scheme, diff, q, a, gt, refs, options=None):
        cat, grp, tbl = cat_group_table(sub, fmt)   # new taxonomy overrides the legacy dim/table args
        qs.append(dict(category=cat, group=grp, dimension=cat, subtype=sub, format=fmt, table=tbl,
                       difficulty_scheme=scheme, difficulty=diff, question=q, answer=a, options=options,
                       gt=gt, refs=[boxs(r) for r in refs], image=img, split=split))

    # ---- judge ----
    pres = [c for c in PROBE if c in present]; absn = [c for c in PROBE if c not in present]
    for c, yes in ([(random.choice(pres), True)] if pres else []) + ([(random.choice(absn), False)] if absn else []):
        inst = [o for o in objs if o["cls"] == c]
        if inst:                                   # present: difficulty = how hard the instance is to see
            diff = min((kitti_level(o) for o in inst), key=ORD.index)
        else:                                      # absent: spread No across difficulties by class size (so Yes/No co-occur per cell -> balanceable)
            diff = "easy" if c in {"bus", "truck", "van"} else ("hard" if c in {"trafficcone", "pedestrian", "motorcyclist", "cyclist"} else "mid")
        _t, a, _ = mcq("Yes" if yes else "No", ["No" if yes else "Yes"])
        add("A", "existence", "judge", "T1", "kitti", diff, tmpl("existence", c=c) + YN_SUFFIX,
            "Yes" if yes else "No", {"present": yes, "class": c}, inst[:1] if inst else [])
    pairs = [(a, b) for i, a in enumerate(ans) for b in ans[i + 1:]]
    for diff, lo, hi in [("easy", 10, 1e9), ("mid", 3, 10), ("hard", 0.5, 3)]:
        cand = [p for p in pairs if lo <= abs(p[0]["d3"] - p[1]["d3"]) < hi]
        if not cand: continue
        a, b = random.choice(cand)
        if random.random() < 0.5: a, b = b, a
        yes = a["d3"] < b["d3"]
        add("C", "relative_depth", "judge", "T1", "distance", diff, tmpl("relative_depth", a=ref(a), b=ref(b)) + YN_SUFFIX,
            "Yes" if yes else "No", {"yes": yes, "depth_gap_m": round(abs(a["d3"] - b["d3"]), 2)}, [a, b])
    epairs = [(a, b) for i, a in enumerate(elig) for b in elig[i + 1:]]
    def vr(p): lo_, hi_ = sorted([p[0]["vol"], p[1]["vol"]]); return (hi_ - lo_) / max(lo_, 1e-6)
    for diff, lo, hi in [("easy", 1.0, 1e9), ("mid", 0.3, 1.0), ("hard", 0.05, 0.3)]:
        cand = [p for p in epairs if lo <= vr(p) < hi]
        if not cand: continue
        a, b = random.choice(cand)
        if random.random() < 0.5: a, b = b, a
        yes = a["vol"] > b["vol"]
        add("C", "size_compare", "judge", "T1", "distance", diff, tmpl("size_compare", a=ref(a), b=ref(b)) + YN_SUFFIX,
            "Yes" if yes else "No", {"yes": yes, "vol_ratio": round(vr((a, b)), 2)}, [a, b])

    # ---- A counting / class ----
    rng, diff = random.choice([(20, "easy"), (40, "mid"), (60, "hard")])
    n = len([o for o in objs if o["cls"] in VEH and o["d3"] < rng])
    add("A", "counting", "open", "T1", "kitti", diff, tmpl("counting", r=rng), str(n), {"count": n, "range_m": rng}, [])
    for o in random.sample(ans, min(3, len(ans))):
        pref = [c for c in ALL_CLS if c != o["cls"] and (c in VEH) == (o["cls"] in VEH)]
        rest = [c for c in ALL_CLS if c != o["cls"]]; random.shuffle(pref); random.shuffle(rest)
        t, a, opt = mcq(o["cls"], pref + rest)
        add("A", "class", "mcq", "T1", "kitti", kitti_level(o), tmpl("class", o=ref(o)) + t, a, {"class": o["cls"]}, [o], opt)

    # ---- C distance / bearing / bev ----
    for o in random.sample(elig, min(4, len(elig))):
        diff = dist_level(o)
        if diff == "hard":
            add("C", "distance", "open", "T2", "distance", diff, tmpl("distance_open", o=ref(o)), "%.1f m" % o["d3"], {"distance_m": round(o["d3"], 2)}, [o])
        else:
            others = sorted(BUCKETS, key=lambda b: abs(BUCKETS.index(b) - BUCKETS.index(bucket(o["d3"]))))
            t, a, opt = mcq(bucket(o["d3"]), others)
            add("C", "distance", "mcq", "T1", "distance", diff, tmpl("distance_mcq", o=ref(o)) + t, a, {"distance_m": round(o["d3"], 2), "bucket": bucket(o["d3"])}, [o], opt)
    for o in random.sample(elig, min(3, len(elig))):
        add("C", "bearing", "open", "T2", "distance", dist_level(o), tmpl("bearing_open", o=ref(o)), "%.1f deg" % o["bear"], {"bearing_deg": round(o["bear"], 1)}, [o])
    for o in random.sample(elig, min(3, len(elig))):
        add("C", "bev_location", "open", "T2", "distance", dist_level(o), tmpl("bev_location", o=ref(o)), "(%.1f, %.1f) m" % (o["loc"][0], o["loc"][2]), {"x_m": round(o["loc"][0], 2), "z_m": round(o["loc"][2], 2)}, [o])

    # ---- B relative_direction (cover all 4) ----
    def reldir(a, b):
        dx = a["loc"][0] - b["loc"][0]; dz = a["loc"][2] - b["loc"][2]
        return ("right" if dx > 0 else "left") if abs(dx) >= abs(dz) else ("behind" if dz > 0 else "front")
    dirg = collections.defaultdict(list)
    for a, b in pairs:
        dirg[reldir(a, b)].append((a, b)); dirg[reldir(b, a)].append((b, a))
    for d in DIRS:
        if not dirg[d]: continue
        a, b = random.choice(dirg[d])
        margin = abs(a["loc"][0] - b["loc"][0]) if d in ("left", "right") else abs(a["loc"][2] - b["loc"][2])
        diff = "easy" if margin > 15 else ("mid" if margin > 5 else "hard")
        t, a_, opt = mcq(d, [x for x in DIRS if x != d])
        add("B", "relative_direction", "mcq", "T1", "distance", diff, tmpl("relative_direction", a=ref(a), b=ref(b)) + t, a_, {"direction": d}, [a, b], opt)

    # ---- E orientation ----
    orn = [o for o in ans if o["cls"] in ORIENTED and o["trunc"] != 2]
    for o in random.sample(orn, min(3, len(orn))):
        diff = dist_level(o)
        if diff == "hard":
            add("E", "orientation", "open", "T2", "distance", diff, tmpl("orientation_open", o=ref(o)), "%.1f deg" % math.degrees(o["ry"]), {"ry_deg": round(math.degrees(o["ry"]), 1)}, [o])
        else:
            corr = o["face4"]; t, a, opt = mcq(corr, [c for c in ["toward", "away", "left", "right"] if c != corr])
            add("E", "orientation", "mcq", "T1", "distance", diff, tmpl("orientation_mcq", o=ref(o)) + t, a, {"facing": corr, "ry_deg": round(math.degrees(o["ry"]), 1)}, [o], opt)

    # ---- F reasoning ----
    cand4 = objs[:4]
    t, a, opt = mcq(ref(objs[0]), [ref(o) for o in cand4 if o is not objs[0]])
    add("F", "reasoning", "mcq", "T1", "distance", "easy", tmpl("reason_closest", lst="; ".join(ref(o) for o in cand4)) + t, a, {"answer_box": boxs(objs[0])}, cand4, opt)
    inr = [o for o in objs if o["d3"] < 30 and o["cls"] in VEH]
    if len(inr) >= 2:
        tt = min(inr, key=lambda o: o["d3"]); t, a, opt = mcq(ref(tt), [ref(o) for o in inr if o is not tt])
        add("F", "reasoning", "mcq", "T1", "distance", "mid", tmpl("reason_range") + t, a, {"answer_box": boxs(tt)}, inr, opt)
    onc = [o for o in objs if o["face4"] == "toward" and o["cls"] in VEH]
    if len(onc) >= 2:
        tt = min(onc, key=lambda o: o["d3"]); t, a, opt = mcq(ref(tt), [ref(o) for o in onc if o is not tt])
        add("F", "reasoning", "mcq", "T1", "distance", "hard", tmpl("reason_oncoming") + t, a, {"answer_box": boxs(tt)}, onc, opt)

    # ---- G description ----
    side = lambda o: "to the right" if o["loc"][0] > 2 else ("to the left" if o["loc"][0] < -2 else "roughly ahead")
    for o in random.sample(ans, min(2, len(ans))):
        desc = ("A %s about %.0f m from the camera, %s, %s." % (o["cls"], o["d3"], side(o), o["face"])) if o["cls"] in ORIENTED \
               else ("A %s about %.0f m from the camera, %s." % (o["cls"], o["d3"], side(o)))
        add("G", "description", "text", "T3", "distance", dist_level(o), tmpl("description", o=ref(o)), desc, {"class": o["cls"], "distance_m": round(o["d3"], 1)}, [o])

    for q in qs:
        q["id"] = qid[0]; qid[0] += 1
        yield q

# ---------------- target sampling: per (subtype,difficulty) cell quota + per-cell answer-balance ----------------
BAL_KEY = {"existence": lambda r: r["answer"], "relative_depth": lambda r: r["answer"], "size_compare": lambda r: r["answer"],
 "class": lambda r: r["gt"]["class"], "relative_direction": lambda r: r["gt"]["direction"],
 "orientation": lambda r: r["gt"].get("facing"), "distance": lambda r: r["gt"].get("bucket")}
def balance_cell(rows):
    if not rows: return rows
    kf = BAL_KEY.get(rows[0]["subtype"])
    if kf is None: return rows
    groups = collections.defaultdict(list); passt = []
    for r in rows:
        k = kf(r); (passt if k is None else groups[k]).append(r)
    if not groups: return passt
    counts = sorted(len(v) for v in groups.values()); cap = counts[(len(counts) - 1) // 2]
    out = list(passt)
    for v in groups.values(): random.shuffle(v); out += v[:cap]
    return out
def sample_target(rows, target):
    cells = collections.defaultdict(list)
    for r in rows: cells[(r["subtype"], r["difficulty"])].append(r)
    for k in list(cells): cells[k] = balance_cell(cells[k])
    avail = {k: len(v) for k, v in cells.items()}; alloc = {k: 0 for k in cells}
    remaining = min(target, sum(avail.values()))
    while remaining > 0:                                  # even fill up to availability (min-quota spirit)
        needy = [k for k in cells if alloc[k] < avail[k]]
        if not needy: break
        share = max(1, remaining // len(needy)); prog = False
        for k in needy:
            inc = min(share, avail[k] - alloc[k], remaining)
            if inc > 0: alloc[k] += inc; remaining -= inc; prog = True
            if remaining <= 0: break
        if not prog: break
    out = []
    for k, v in cells.items():
        random.shuffle(v); out += v[:alloc[k]]
    # final exact 50/50 for binary-judge subtypes (cells may not co-occur Yes/No)
    for sub in ("existence", "relative_depth", "size_compare"):
        grp = collections.defaultdict(list)
        for r in out:
            if r["subtype"] == sub: grp[r["answer"]].append(r)
        if len(grp) == 2:
            m = min(len(v) for v in grp.values()); keep = set()
            for v in grp.values():
                random.shuffle(v)
                for r in v[:m]: keep.add(id(r))
            out = [r for r in out if r["subtype"] != sub or id(r) in keep]
    random.shuffle(out); return out

def to_sft(q):
    return {"messages": [{"role": "user", "content": "<image>" + q["question"]},
                         {"role": "assistant", "content": q["answer"]}], "images": [q["image"]]}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-imgs", type=int, default=12000)
    ap.add_argument("--val-imgs", type=int, default=4676)
    ap.add_argument("--target-train", type=int, default=45000)
    ap.add_argument("--target-test", type=int, default=8000)
    ap.add_argument("--out", default=os.path.join(REPO, "data", "MetricRoadVQA"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed); os.makedirs(args.out, exist_ok=True)

    raw = []; qid = [0]; marks = {}; ncap = {"train": args.train_imgs, "val": args.val_imgs}
    for split in ("train", "val"):
        imgs = sorted(glob.glob(os.path.join(REPO, IMG_REL[split], "*.jpg")))
        if not imgs:
            raise FileNotFoundError("No JPG images found: " + IMG_REL[split])
        if ncap[split]: imgs = imgs[:ncap[split]]
        for ip in imgs:
            name = os.path.splitext(os.path.basename(ip))[0]
            lab = os.path.join(LABD, name + ".txt")
            if not os.path.exists(lab): continue
            objs = prep(parse(lab))
            if objs is None: continue
            marked_abs = os.path.abspath(os.path.join(args.out, "marked", split, name + ".jpg"))
            marked_rel = os.path.relpath(marked_abs, REPO)
            marks[marked_abs] = (ip, objs)
            for q in gen_image(objs, marked_rel, split, qid): raw.append(q)
        print("candidates after %s: %d (from %d imgs)" % (split, len(raw), len(imgs)))

    train = sample_target([r for r in raw if r["split"] == "train"], args.target_train)
    test = sample_target([r for r in raw if r["split"] == "val"], args.target_test)
    all_qa = train + test

    used = set(os.path.abspath(os.path.join(REPO, q["image"])) for q in all_qa)   # render only selected images
    print("rendering %d marked images ..." % len(used))
    for abs_, (src, objs) in marks.items():
        if abs_ in used: render_marked(src, objs, abs_)

    id_boxes = {os.path.relpath(path, REPO): {str(o["id"]): boxs(o) for o in objs}
                for path, (_, objs) in marks.items() if path in used}
    with open(os.path.join(args.out, "id_box_map.json"), "w") as f:
        json.dump(id_boxes, f)

    with open(os.path.join(args.out, "dataset.jsonl"), "w") as f:
        for q in all_qa: f.write(json.dumps(q, ensure_ascii=False) + "\n")
    for split, rows in (("train", train), ("val", test)):
        json.dump([to_sft(q) for q in rows], open(os.path.join(args.out, "sft_%s.json" % split), "w"), ensure_ascii=False, indent=1)

    lines = ["total %d | train %d | test(val) %d | images used %d" % (len(all_qa), len(train), len(test), len(used)),
             "by dimension: %s" % dict(collections.Counter(q["dimension"] for q in all_qa)),
             "by difficulty: %s" % dict(collections.Counter(q["difficulty"] for q in all_qa)),
             "by format: %s" % dict(collections.Counter(q["format"] for q in all_qa)), "--- per subtype (train/test) ---"]
    sub = collections.defaultdict(lambda: [0, 0])
    for q in all_qa: sub[(q["dimension"], q["subtype"])][0 if q["split"] == "train" else 1] += 1
    for k in sorted(sub): lines.append("  %s/%s : %d / %d" % (k[0], k[1], sub[k][0], sub[k][1]))
    lines.append("--- answer balance (post) ---")
    for s, kf in BAL_KEY.items():
        c = collections.Counter(kf(r) for r in all_qa if r["subtype"] == s and kf(r) is not None)
        if c: lines.append("  %-18s %s" % (s, dict(c.most_common())))
    open(os.path.join(args.out, "stats.txt"), "w").write("\n".join(lines))
    print("\n".join(lines)); print("\nWROTE ->", args.out)

if __name__ == "__main__":
    main()
