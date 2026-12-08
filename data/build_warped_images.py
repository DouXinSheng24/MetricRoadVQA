#!/usr/bin/env python
"""Build log-depth warped Rope3D marked scene images."""
import argparse
import json
import multiprocessing as mp
import os
import sys

from PIL import Image

from pathlib import Path
REPO = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, REPO)

from gar.gar import draw_som, warp_box, warp_image, gar_v


ID_BOX = os.path.join(REPO, "data/MetricRoadVQA/id_box_map.json")
IMG_POOL = os.environ.get("METRICROAD_IMAGE_POOL", os.path.join(REPO, "external", "images"))
OUT_ROOT = os.path.join(REPO, "data/MetricRoadVQA/warped")
WARP_SHAPE = "logz"


def _job(item):
    rel, boxes = item
    try:
        parts = rel.split("/")
        split = parts[parts.index("marked") + 1]
        stem = os.path.splitext(os.path.basename(rel))[0]
        src = os.path.join(IMG_POOL, split + "_img", stem + ".jpg")
        dst = os.path.join(OUT_ROOT, split, stem + ".jpg")
        if not os.path.exists(src):
            return False, "missing original: %s" % src
        wm = gar_v(stem, shape=WARP_SHAPE)
        with Image.open(src) as im:
            warped = warp_image(im, wm)
        out_boxes = {num: warp_box(box, wm) for num, box in boxes.items()}
        marked = draw_som(warped, out_boxes)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        marked.save(dst, quality=92)
        return True, dst
    except Exception as e:
        return False, "%s: %s" % (rel, e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id-box-map", default=ID_BOX)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--warp-shape", choices=["logz", "linearz", "invz"], default="logz")
    args = ap.parse_args()

    global OUT_ROOT, WARP_SHAPE
    WARP_SHAPE = args.warp_shape
    OUT_ROOT = os.path.join(REPO, "data/MetricRoadVQA/warped" if args.warp_shape == "logz" else "data/MetricRoadVQA/warped_%s" % args.warp_shape)

    with open(args.id_box_map) as f:
        items = sorted(json.load(f).items())
    if args.limit:
        items = items[:args.limit]

    ok = fail = 0
    with mp.Pool(args.workers) as pool:
        for i, (good, msg) in enumerate(pool.imap_unordered(_job, items), 1):
            if good:
                ok += 1
            else:
                fail += 1
                print("[skip] %s" % msg, flush=True)
            if i % 1000 == 0 or i == len(items):
                print("[progress] %d/%d ok=%d skip=%d" % (i, len(items), ok, fail), flush=True)
    print("[done] ok=%d skip=%d out=%s" % (ok, fail, OUT_ROOT), flush=True)


if __name__ == "__main__":
    main()
