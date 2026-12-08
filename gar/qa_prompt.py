#!/usr/bin/env python
"""Canonical prompt for the Rope3D metric-spatial QA — SINGLE source of truth for BOTH eval and training.
Keep train==test identical: same SYSTEM, same per-format answer instruction, same MAX_PIXELS, same chat structure.
Only change here, never inline elsewhere.
"""

import ast, os, re, json
from PIL import Image

from pathlib import Path
REPO = str(Path(__file__).resolve().parents[1])
MAX_PIXELS = 262144   # ~512x512 visual-token budget (~384 vision tokens); MUST match between train and eval

# ---- dual-stream foveation: crop the objects the QUESTION names (leak-free by construction) ----
# Crop targets come from the object numbers written in the QUESTION text (not from refs/answer). Boxes are
# looked up in data/MetricRoadVQA/id_box_map.json (saved by data/build_rope3d_qa.py) and ordered by object
# number (random => answer-independent). Consequences, with NO per-subtype special-casing:
#   existence/counting -> question names no "object N" -> no crop (auto).
#   reasoning          -> question names its options   -> crop exactly those, order by number (no leak).
#   orientation/class/metric -> crop the named subject (answer is its attribute, not leaked by a zoom-in).
_ID_BOX_MAP = None
def _id_box_map():
    global _ID_BOX_MAP
    if _ID_BOX_MAP is None:
        with open(os.path.join(REPO, "data/MetricRoadVQA/id_box_map.json")) as f:
            _ID_BOX_MAP = json.load(f)
    return _ID_BOX_MAP

def question_crop_boxes(image_path, question, max_crops=4):
    """Boxes of the objects NAMED in the question, ordered by object number, capped at max_crops."""
    nums = sorted({int(n) for n in re.findall(r"object (\d+)", question)})
    if not nums:
        return []
    m = _id_box_map().get(os.path.relpath(image_path, REPO), {})
    return [m[str(n)] for n in nums if str(n) in m][:max_crops]

# System: only the scene/marker convention (no rigid answer-format rule -- that is per question type below).
SYSTEM = (
    "You are a traffic-scene analyst for a fixed roadside surveillance camera. "
    "Objects are marked with numbered red boxes; \"object N\" always refers to the box labeled N in the image. "
    "Use the image to answer accurately."
)

# Per-format answer instruction (appended to the question). Note: text/description must NOT be told "no explanation".
FORMAT_INSTR = {
    "judge": "Answer with only Yes or No.",
    "mcq":   "Answer with only the option letter (A/B/C/D).",
    "open":  "Answer with only the numeric value and its unit (or coordinates); no explanation.",
    "text":  "Answer with a single concise descriptive sentence.",
}

def _user_text(question, fmt):
    instr = FORMAT_INSTR.get(fmt, "")
    return question + ("\n" + instr if instr else "")

def _scene_image_path(image_path, use_warp, warp_shape="logz"):
    if not use_warp:
        return image_path
    warp_dir = "/warped/" if warp_shape == "logz" else "/warped_%s/" % warp_shape
    return image_path.replace("/marked/", warp_dir)

def build_crop_entries(image_path, boxes, pad=0.4, crop_max_pixels=200704):
    """Crop each given box (str '[x1,y1,x2,y2]', padded) from the marked image -> message image entries."""
    if not boxes:
        return []
    entries = []
    with Image.open(image_path) as im:
        im = im.convert("RGB")
        W, H = im.size
        for ref in boxes:
            try:
                x1, y1, x2, y2 = [float(v) for v in ast.literal_eval(ref)]
            except Exception:
                continue
            if x2 < x1: x1, x2 = x2, x1
            if y2 < y1: y1, y2 = y2, y1
            bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
            dx, dy = bw * pad, bh * pad
            l = max(0, int(x1 - dx)); t = max(0, int(y1 - dy))
            r = min(W, int(x2 + dx)); b = min(H, int(y2 + dy))
            if r <= l: r = min(W, l + 1)
            if b <= t: b = min(H, t + 1)
            entries.append({"type": "image", "image": im.crop((l, t, r, b)).copy(), "max_pixels": crop_max_pixels})
    return entries

def build_messages(image_path, question, fmt, max_pixels=MAX_PIXELS,
                   use_crops=False, crop_pad=0.4, crop_max_pixels=200704, max_crops=4, use_warp=False,
                   scene_image=None, warp_shape="logz"):
    """Inference/eval messages (no assistant turn). Apply processor.apply_chat_template(..., add_generation_prompt=True)."""
    content = [{"type": "image", "image": scene_image if scene_image is not None else _scene_image_path(image_path, use_warp, warp_shape), "max_pixels": max_pixels}]
    boxes = question_crop_boxes(image_path, question, max_crops) if use_crops else []
    crop_entries = build_crop_entries(image_path, boxes, crop_pad, crop_max_pixels)
    if crop_entries:
        content.append({"type": "text", "text": "Zoomed-in high-resolution view(s) of the referenced object(s):"})
        content.extend(crop_entries)
    content.append({"type": "text", "text": _user_text(question, fmt)})
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": content},
    ]

def build_messages_train(image_path, question, fmt, answer, max_pixels=MAX_PIXELS,
                         use_crops=False, crop_pad=0.4, crop_max_pixels=200704, max_crops=4, use_warp=False,
                         scene_image=None, warp_shape="logz"):
    """Training messages = inference messages + assistant answer turn (SFT loss on the answer)."""
    return build_messages(image_path, question, fmt, max_pixels, use_crops,
                          crop_pad, crop_max_pixels, max_crops, use_warp, scene_image, warp_shape) + [
        {"role": "assistant", "content": answer},
    ]
