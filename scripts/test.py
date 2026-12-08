#!/usr/bin/env python
"""Qwen inference followed by automatic scoring; use --score-only for saved predictions."""
import argparse, collections, contextlib, glob, io, json, math, os, re, sys
from pathlib import Path
REPO = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, REPO)
MAX_PIXELS = 262144

def load_runtime():
    global load_model, build_messages, process_vision_info, torch
    global install_gp_rope, scene_metric_hw, set_scene_hw
    global attn_col_profile, attn_row_col_profiles, render_fovea_sd_scene
    global render_gar_scene, render_attwarp_scene, render_two_plane_scene
    from gar.llm.qwen_vl import load_model
    from gar.qa_prompt import build_messages, MAX_PIXELS   # shared canonical prompt (train==test)
    from gar.gp_rope import install_gp_rope, scene_metric_hw, set_scene_hw
    from gar.gar import attn_col_profile, attn_row_col_profiles, render_fovea_sd_scene, render_gar_scene, render_attwarp_scene, render_two_plane_scene
    from qwen_vl_utils import process_vision_info
    import torch

def yesno(s):
    m = re.search(r"\b(yes|no)\b", s.lower()); return m.group(1) if m else ""
def letter(s):
    m = re.search(r"[A-G]", s.upper()); return m.group(0) if m else ""
def nums(s):
    return [float(x) for x in re.findall(r"-?\d+\.?\d*", s)]
def first_num(s):
    n = nums(s); return n[0] if n else None
def first_int(s):
    m = re.search(r"-?\d+", s); return int(m.group(0)) if m else None
def circ(a, b):
    d = abs(a - b) % 360; return min(d, 360 - d)

def _score_predictions(out):
    args = argparse.Namespace(out=out)
    rows = []
    for p in sorted(glob.glob(os.path.join(args.out, "preds_shard*.jsonl"))):
        rows += [json.loads(l) for l in open(p)]
    print("loaded %d predictions from %s" % (len(rows), args.out))
    if not rows: raise ValueError("No predictions found in " + out)
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate prediction IDs; use a separate output directory per test run")

    # ---------- T1: accuracy ----------
    DIFFS = ["easy", "mid", "hard"]
    t1_subs = ["existence", "relative_depth", "size_compare", "class", "relative_direction",
               "orientation", "distance", "counting", "reasoning"]
    def is_correct(r):
        f, sub, gt, pred = r["format"], r["subtype"], r["gt"], r["pred"]
        if f == "judge": return yesno(pred) == gt.lower(), yesno(pred) == ""
        if f == "mcq": return letter(pred) == gt.strip()[:1], letter(pred) == ""
        if sub == "counting":
            pi = first_int(pred); return (pi is not None and pi == int(gt)), (pi is None)
        return None, None  # not a T1 acc item (open regression / text)
    # per (subtype, difficulty)
    cell = collections.defaultdict(lambda: [0, 0, 0])  # correct, total, parsefail
    for r in rows:
        ok, fail = is_correct(r)
        if ok is None: continue
        c = cell[(r["subtype"], r["difficulty"])]
        c[0] += ok; c[1] += 1; c[2] += fail
    print("\n===== TABLE 1: accuracy (acc% | E/M/H) =====")
    print("%-20s %6s %6s %6s %7s %6s" % ("subtype", "Easy", "Mid", "Hard", "Overall", "fail%"))
    macro = []
    for s in t1_subs:
        tot = [0, 0, 0]; line = []
        for d in DIFFS:
            c = cell.get((s, d), [0, 0, 0])
            acc = 100 * c[0] / c[1] if c[1] else float("nan")
            line.append(acc); tot[0] += c[0]; tot[1] += c[1]; tot[2] += c[2]
        if tot[1] == 0: continue
        ov = 100 * tot[0] / tot[1]; macro.append(ov)
        fl = 100 * tot[2] / tot[1]
        print("%-20s %6.1f %6.1f %6.1f %7.1f %6.1f" % (s, line[0], line[1], line[2], ov, fl))
    # balanced acc per categorical subtype (mean recall over gt labels)
    print("\n--- balanced accuracy (mean per-gt-label recall) ---")
    for s in ["existence", "relative_depth", "size_compare", "class", "relative_direction", "orientation"]:
        sub = [r for r in rows if r["subtype"] == s and r["format"] in ("judge", "mcq")]
        if not sub: continue
        bylab = collections.defaultdict(lambda: [0, 0])
        for r in sub:
            ok = (yesno(r["pred"]) == r["gt"].lower()) if r["format"] == "judge" else (letter(r["pred"]) == r["gt"][:1])
            key = r["gt"]
            bylab[key][0] += ok; bylab[key][1] += 1
        bal = sum(v[0] / v[1] for v in bylab.values()) / len(bylab)
        mic = sum(v[0] for v in bylab.values()) / sum(v[1] for v in bylab.values())
        print("  %-20s micro %.1f%%  balanced %.1f%%  (chance≈%.0f%%)" % (s, 100*mic, 100*bal, 100/len(bylab)))
    print("\nMACRO T1 acc (mean over subtypes): %.1f%%" % ((sum(macro)/len(macro) if macro else float("nan"))))

    # ---------- T2: regression error ----------
    print("\n===== TABLE 2: regression error (mean over parsed | fail%) =====")
    def gt_num(g): return first_num(g)
    t2 = {"distance": ("MAE m", lambda gt, pr: abs(gt_num(gt) - first_num(pr))),
          "bearing": ("err deg", lambda gt, pr: circ(gt_num(gt), first_num(pr))),
          "orientation": ("err deg", lambda gt, pr: circ(gt_num(gt), first_num(pr)))}
    for s, (unit, fn) in t2.items():
        sub = [r for r in rows if r["subtype"] == s and r["format"] == "open"]
        if not sub: continue
        errs = []; fail = 0
        for r in sub:
            if first_num(r["pred"]) is None: fail += 1; continue
            try: errs.append(fn(r["gt"], r["pred"]))
            except Exception: fail += 1
        me = sum(errs)/len(errs) if errs else float("nan")
        print("  %-14s %-8s %.2f   (n=%d, fail %.0f%%)" % (s, unit, me, len(sub), 100*fail/len(sub)))
    # bev_location: euclidean over (x,z)
    bev = [r for r in rows if r["subtype"] == "bev_location"]
    if bev:
        errs = []; fail = 0
        for r in bev:
            pn = nums(r["pred"]); gn = nums(r["gt"])
            if len(pn) < 2 or len(gn) < 2: fail += 1; continue
            errs.append(math.hypot(pn[0]-gn[0], pn[1]-gn[1]))
        me = sum(errs)/len(errs) if errs else float("nan")
        print("  %-14s %-8s %.2f   (n=%d, fail %.0f%%)" % ("bev_location", "MAE m", me, len(bev), 100*fail/len(bev)))

    # ---------- T3: caption ----------
    cap = [r for r in rows if r["subtype"] == "description"]
    if cap:
        print("\n===== TABLE 3: description (n=%d) =====" % len(cap))
        try:
            from pycocoevalcap.cider.cider import Cider
            from pycocoevalcap.bleu.bleu import Bleu
            from pycocoevalcap.rouge.rouge import Rouge
            gts = {str(i): [r["gt"]] for i, r in enumerate(cap)}
            res = {str(i): [r["pred"] if r["pred"].strip() else "."] for i, r in enumerate(cap)}
            print("  CIDEr %.3f" % Cider().compute_score(gts, res)[0])
            print("  ROUGE_L %.3f" % Rouge().compute_score(gts, res)[0])
            print("  BLEU4 %.3f" % Bleu(4).compute_score(gts, res)[0][3])
        except Exception as e:
            print("  (pycocoevalcap unavailable: %s) — skip caption metrics" % e)

    json.dump({"n": len(rows), "macro_t1_acc": (sum(macro)/len(macro) if macro else float("nan"))},
              open(os.path.join(args.out, "metrics.json"), "w"), indent=1)
    print("\nWROTE", os.path.join(args.out, "metrics.json"))


def score_predictions(out, expected_ids=None):
    """Score saved predictions and persist the same report printed to the terminal."""
    if expected_ids is not None:
        rows = [json.loads(line) for path in sorted(Path(out).glob("preds_shard*.jsonl"))
                for line in path.open() if line.strip()]
        if len(rows) != len(expected_ids) or {r["id"] for r in rows} != set(expected_ids):
            raise ValueError("Incomplete or unexpected prediction IDs; refusing to score")
    report = io.StringIO()
    with contextlib.redirect_stdout(report):
        _score_predictions(out)
    text = report.getvalue()
    (Path(out) / "score.txt").write_text(text)
    print(text, end="")


def finish_and_score(args, expected_ids):
    """The last completed shard validates the merged IDs and scores once."""
    import fcntl
    config = vars(args).copy()
    config.pop("shard")
    marker = Path(args.out) / ("preds_shard%d.complete.json" % args.shard)
    temporary = marker.with_suffix(".tmp")
    temporary.write_text(json.dumps(config, sort_keys=True))
    os.replace(temporary, marker)
    with open(Path(args.out) / ".score.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for shard in range(args.nshards):
            path = Path(args.out) / ("preds_shard%d.complete.json" % shard)
            if not path.exists() or json.loads(path.read_text()) != config:
                print("Shard %d complete; scoring will run after all shards finish." % args.shard)
                return
        score_predictions(args.out, expected_ids)

def gar_profile(model, proc, row, max_pixels, use_vwarp, gp_rope=False):
    img = os.path.join(REPO, row["image"])
    msgs = build_messages(img, row["question"], row["format"], max_pixels, use_warp=use_vwarp)
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    imgs, vids = process_vision_info(msgs)
    inputs = proc(text=[text], images=imgs, videos=vids, padding=True, return_tensors="pt").to("cuda:0")
    gp_hw = None
    if gp_rope:
        gh0, gw0 = int(inputs["image_grid_thw"][0, 1]), int(inputs["image_grid_thw"][0, 2])
        gp_hw = scene_metric_hw(img, gh0, gw0)
    with torch.no_grad():
        set_scene_hw(model, gp_hw)
        try:
            out = model(**inputs, output_attentions=True)
        finally:
            set_scene_hw(model, None)
    return attn_row_col_profiles(inputs, out.attentions)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(REPO, "data/MetricRoadVQA/dataset.jsonl"))
    ap.add_argument("--model", default=os.path.join(REPO, "pretrained/Qwen2.5-VL-3B-Instruct"))
    ap.add_argument("--split", default="val")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(REPO, "outputs/zeroshot_qwen25vl"))
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--max-pixels", type=int, default=MAX_PIXELS)   # from shared qa_prompt
    ap.add_argument("--crops", action="store_true")                 # add high-res referenced-object crops after the scene image
    ap.add_argument("--crop-pad", type=float, default=0.4)
    ap.add_argument("--crop-max-pixels", type=int, default=200704)
    ap.add_argument("--max-crops", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)             # debug: cap shard size
    ap.add_argument("--lora", default="")                       # LoRA adapter ckpt; empty = zero-shot
    ap.add_argument("--gp-rope", action="store_true")           # metric ground-plane h/w RoPE for scene image tokens only
    ap.add_argument("--warp", action="store_true")              # use pre-rendered log-Z warped scene image; crops stay original
    ap.add_argument("--warp-shape", choices=["logz", "linearz", "invz"], default="logz")
    ap.add_argument("--gar-h", action="store_true")             # uniform vertical + attention-allocated horizontal warp
    ap.add_argument("--gar-vh", action="store_true")            # log-Z vertical + attention-allocated horizontal warp
    ap.add_argument("--attwarp-vh", action="store_true")        # attention-only vertical + horizontal warp (AttWarp baseline)
    ap.add_argument("--fovea-sd", action="store_true")          # frozen training-set spatial KDE warp (FOVEA-SD baseline)
    ap.add_argument("--fovea-prior", default=os.path.join(REPO, "data/MetricRoadVQA/fovea_sd_prior.npz"))
    ap.add_argument("--two-plane", action="store_true")         # frozen two-plane perspective-prior warp baseline
    ap.add_argument("--two-plane-prior", default=os.path.join(REPO, "data/MetricRoadVQA/two_plane_prior.json"))
    ap.add_argument("--gar-floor", type=float, default=0.5)
    ap.add_argument("--gar-sigma", type=float, default=1.5)
    ap.add_argument("--score-only", action="store_true", help="Score saved predictions without loading a model")
    args = ap.parse_args()
    if args.score_only:
        score_predictions(args.out)
        return
    if args.nshards < 1 or not 0 <= args.shard < args.nshards:
        ap.error("Require nshards >= 1 and 0 <= shard < nshards")
    if args.limit < 0:
        ap.error("limit must be nonnegative")
    if sum((args.gar_h, args.gar_vh, args.attwarp_vh, args.fovea_sd, args.two_plane)) > 1:
        ap.error("only one non-uniform warp mode may be set")
    if (args.gar_h or args.gar_vh or args.attwarp_vh or args.fovea_sd or args.two_plane) and (args.crops or args.warp):
        ap.error("non-uniform warp modes cannot be combined with --crops or --warp")
    if args.fovea_sd and not os.path.exists(args.fovea_prior):
        ap.error("FOVEA prior not found: %s; supply a generated FOVEA-SD prior" % args.fovea_prior)
    if args.two_plane and not os.path.exists(args.two_plane_prior):
        ap.error("Two-Plane prior not found: %s; supply a generated two-plane prior" % args.two_plane_prior)
    os.makedirs(args.out, exist_ok=True)

    rows = [json.loads(l) for l in open(args.data)]
    rows = [r for r in rows if r["split"] == args.split]
    if not rows:
        raise ValueError("No questions in requested split")
    expected_ids = [r["id"] for i, r in enumerate(rows)
                    if not args.limit or i // args.nshards < args.limit]
    rows = [r for i, r in enumerate(rows) if i % args.nshards == args.shard]
    if args.limit: rows = rows[:args.limit]

    marker = Path(args.out) / ("preds_shard%d.complete.json" % args.shard)
    marker.unlink(missing_ok=True)
    load_runtime()
    model, proc = load_model(args.model, "cuda:0")
    if args.gp_rope:
        install_gp_rope(model)
    if args.lora:                                               # load LoRA adapter for finetuned eval
        from gar.modules.lora import add_lora
        ck = torch.load(args.lora, map_location="cpu")
        has_vit_lora = any(k.startswith("visual") for k in ck["state_dict"])
        add_lora(model, r=ck.get("lora_r", 16), alpha=ck.get("alpha", 32), vit=has_vit_lora)
        _, unexp = model.load_state_dict(ck["state_dict"], strict=False)
        model.to("cuda:0").eval()
        print("[lora] loaded %d adapter tensors from %s; unexpected=%d" % (len(ck["state_dict"]), args.lora, len(unexp)), flush=True)
        if unexp:
            print("[lora][WARN] adapter keys did not attach (naming mismatch?): %s ..." % unexp[:3], flush=True)
    outp = os.path.join(args.out, "preds_shard%d.jsonl" % args.shard)
    n = 0
    with open(outp, "w") as f:
        for r in rows:
            img = os.path.join(REPO, r["image"])
            scene_image = None
            use_warp = args.warp
            if args.fovea_sd:
                scene_image, _, _ = render_fovea_sd_scene(img, r["split"], args.fovea_prior)
                use_warp = False
            elif args.two_plane:
                scene_image, _, _ = render_two_plane_scene(img, r["split"], args.two_plane_prior)
                use_warp = False
            elif args.gar_h or args.gar_vh or args.attwarp_vh:
                prof = gar_profile(model, proc, r, args.max_pixels, args.gar_vh, args.gp_rope)
                if args.attwarp_vh:
                    scene_image, _, _ = render_attwarp_scene(img, r["split"], prof[0], prof[1],
                                                               floor=args.gar_floor, sigma=args.gar_sigma)
                else:
                    scene_image, _ = render_gar_scene(img, r["split"], prof[1], use_vwarp=args.gar_vh,
                                                      floor=args.gar_floor, sigma=args.gar_sigma)
                use_warp = False
            msgs = build_messages(img, r["question"], r["format"], args.max_pixels,
                                  use_crops=args.crops, crop_pad=args.crop_pad,
                                  crop_max_pixels=args.crop_max_pixels, max_crops=args.max_crops,
                                  use_warp=use_warp, scene_image=scene_image, warp_shape=args.warp_shape)   # train==test prompt
            text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            imgs, vids = process_vision_info(msgs)
            inputs = proc(text=[text], images=imgs, videos=vids, padding=True, return_tensors="pt").to("cuda:0")
            gp_hw = None
            if args.gp_rope:
                gh0, gw0 = int(inputs["image_grid_thw"][0, 1]), int(inputs["image_grid_thw"][0, 2])
                gp_hw = scene_metric_hw(img, gh0, gw0)
            with torch.no_grad():
                set_scene_hw(model, gp_hw)
                try:
                    gen = model.generate(**inputs, max_new_tokens=args.max_new, do_sample=False)
                finally:
                    set_scene_hw(model, None)
            trim = [o[len(i):] for i, o in zip(inputs.input_ids, gen)]
            pred = proc.batch_decode(trim, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()
            f.write(json.dumps({"id": r["id"], "dimension": r["dimension"], "subtype": r["subtype"],
                                "format": r["format"], "difficulty": r["difficulty"], "table": r["table"],
                                "gt": r["answer"], "pred": pred}, ensure_ascii=False) + "\n")
            n += 1
            if n % 200 == 0:
                f.flush(); print("[shard %d] %d/%d" % (args.shard, n, len(rows)), flush=True)
    print("[shard %d] DONE %d -> %s" % (args.shard, n, outp), flush=True)

    finish_and_score(args, expected_ids)


if __name__ == "__main__":
    main()
