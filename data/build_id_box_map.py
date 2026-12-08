#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build the per-image {object-number -> 2D box} mapping that dataset.jsonl drops.

Object numbers are assigned RANDOMLY per image by build_rope3d_qa.prep() (random.shuffle), tied to the
global RNG order -> not in Rope3D, and only ~8% recoverable from dataset.jsonl single-object questions.
So we REPLAY build_rope3d_qa's exact main loop (same seed, same sorted-glob order, consuming prep+gen_image
to keep the RNG in sync) and read {o["id"]: box} straight off the prepped objects. This reproduces the
numbering that the current marked images / dataset.jsonl use.

Correctness is then CROSS-CHECKED against the 25,232 unambiguous (single "object N" + single ref) pairs
already in dataset.jsonl: they must all agree (0 conflicts) -> proves the replay matched the real numbering.

  python data/build_id_box_map.py            # -> data/MetricRoadVQA/id_box_map.json
"""
import os, sys, glob, json, re, random, collections
from pathlib import Path
REPO = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, os.path.join(REPO, "data"))
import build_rope3d_qa as B

def replay(train_imgs=12000, val_imgs=4676, seed=0):
    """Reproduce build_rope3d_qa.main()'s numbering loop; return {marked_rel: {id: box_str}}."""
    random.seed(seed)                                  # SAME seed as the build
    qid = [0]; ncap = {"train": train_imgs, "val": val_imgs}
    mapping = {}
    for split in ("train", "val"):
        imgs = sorted(glob.glob(os.path.join(REPO, B.IMG_REL[split], "*.jpg")))   # SAME sorted order
        if ncap[split]:
            imgs = imgs[:ncap[split]]
        for ip in imgs:
            name = os.path.splitext(os.path.basename(ip))[0]
            lab = os.path.join(B.LABD, name + ".txt")
            if not os.path.exists(lab):
                continue
            objs = B.prep(B.parse(lab))                # prep() does random.shuffle(ids) -> consumes RNG
            if objs is None:
                continue
            marked_abs = os.path.join(REPO, "data", "MetricRoadVQA", "marked", split, name + ".jpg")
            marked_rel = os.path.relpath(marked_abs, REPO)
            mapping[marked_rel] = {o["id"]: B.boxs(o) for o in objs}   # numbering already assigned by prep
            for _ in B.gen_image(objs, marked_rel, split, qid):        # MUST consume: keeps RNG in sync
                pass
    return mapping

def main():
    out = os.path.join(REPO, "data/MetricRoadVQA/id_box_map.json")
    print("[replay] reproducing build_rope3d_qa numbering ...", flush=True)
    mapping = replay()
    print("[replay] %d images mapped (avg %.1f objs/img)" %
          (len(mapping), sum(len(v) for v in mapping.values()) / max(1, len(mapping))), flush=True)

    # ---- cross-check against unambiguous single-object pairs in dataset.jsonl ----
    rows = [json.loads(l) for l in open(os.path.join(REPO, "data/MetricRoadVQA/dataset.jsonl"))]
    checked = conflict = 0
    for r in rows:
        nums = re.findall(r"object (\d+)", r["question"])
        if len(set(nums)) == 1 and len(r["refs"]) == 1:
            img, box, n = r["image"], r["refs"][0], int(nums[0])
            m = mapping.get(img, {})
            if m.get(n) is not None:
                checked += 1
                if m[n] != box:
                    conflict += 1
    print("[verify] single-object cross-check: %d checked, %d conflicts" % (checked, conflict), flush=True)

    # ---- coverage on reasoning refs (was 8%% via dataset recovery) ----
    rea = [r for r in rows if r["subtype"] == "reasoning"]
    box2num = {img: {b: n for n, b in v.items()} for img, v in mapping.items()}
    tot = res = 0
    for r in rea:
        known = box2num.get(r["image"], {})
        tot += len(r["refs"]); res += sum(1 for b in r["refs"] if b in known)
    print("[verify] reasoning refs resolvable: %d/%d (%.1f%%)" % (res, tot, 100 * res / tot), flush=True)

    if conflict == 0 and checked > 1000:
        json.dump(mapping, open(out, "w"))
        print("[ok] 0 conflicts -> numbering reproduced correctly. WROTE %s (%d imgs)" % (out, len(mapping)))
    else:
        print("[ABORT] conflicts>0 or too few checks -> replay did NOT reproduce numbering; NOT writing.", flush=True)
        sys.exit(1)

if __name__ == "__main__":
    main()
