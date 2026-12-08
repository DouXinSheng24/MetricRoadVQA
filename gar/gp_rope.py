"""Ground-plane RoPE: replace scene-image h/w M-RoPE indices with metric ground coords."""
import os
from types import MethodType

import numpy as np
import torch
from PIL import Image

from pathlib import Path
REPO = str(Path(__file__).resolve().parents[1])
CALIB_ROOT = os.environ.get("ROPE3D_ROOT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "external", "Rope3D"))
IMAGE_TOKEN_ID = 151655

ZMIN, ZMAX = 0.0, 120.0
XMIN, XMAX = -60.0, 60.0
EPS = 1e-9

_CALIB = {}


def load_calib(stem):
    """Return fx,fy,cx,cy,(a,b,c,d0) for a Rope3D marked-image stem."""
    if stem in _CALIB:
        return _CALIB[stem]
    cpath = os.path.join(CALIB_ROOT, "calib", stem + ".txt")
    dpath = os.path.join(CALIB_ROOT, "denorm", stem + ".txt")
    p2 = None
    with open(cpath) as f:
        for line in f:
            if line.startswith("P2:"):
                p2 = [float(x) for x in line.split()[1:]]
                break
    if p2 is None or len(p2) != 12:
        raise ValueError("bad P2 calibration in %s" % cpath)
    with open(dpath) as f:
        plane = [float(x) for x in f.read().split()[:4]]
    if len(plane) != 4:
        raise ValueError("bad ground plane in %s" % dpath)
    out = (p2[0], p2[5], p2[2], p2[6], tuple(plane))
    _CALIB[stem] = out
    return out


def _stem(image_path):
    return os.path.splitext(os.path.basename(str(image_path)))[0]


def _ground_point(u, v, calib):
    fx, fy, cx, cy, (a, b, c, d0) = calib
    dx, dy, dz = (u - cx) / fx, (v - cy) / fy, 1.0
    denom = a * dx + b * dy + c * dz
    if abs(denom) < EPS:
        return None
    t = -d0 / denom
    if t <= 0:
        return None
    return t * dx, t * dz


def scene_metric_hw(image_path, gh0, gw0):
    """Return metric h/w values and valid mask for scene LLM tokens, row-major."""
    h2, w2 = int(gh0) // 2, int(gw0) // 2
    with Image.open(image_path) as im:
        w0, h0 = im.size
    sx, sy = w0 / (float(gw0) * 14.0), h0 / (float(gh0) * 14.0)
    calib = load_calib(_stem(image_path))
    h_vals, w_vals, valid = [], [], []
    for r in range(h2):
        for col in range(w2):
            u = (col + 0.5) * 28.0 * sx
            v = (r + 0.5) * 28.0 * sy
            p = _ground_point(u, v, calib)
            if p is None:
                h_vals.append(float(r)); w_vals.append(float(col)); valid.append(False)
                continue
            x, z = p
            z = min(max(z, ZMIN), ZMAX)
            x = min(max(x, XMIN), XMAX)
            h_vals.append((ZMAX - z) / (ZMAX - ZMIN) * (h2 - 1))
            w_vals.append((x - XMIN) / (XMAX - XMIN) * (w2 - 1))
            valid.append(True)
    return (np.asarray(h_vals, dtype=np.float32),
            np.asarray(w_vals, dtype=np.float32),
            np.asarray(valid, dtype=np.bool_))


def set_scene_hw(model, tup_or_None):
    target = model.module if hasattr(model, "module") else model
    target._gp_scene_hw = tup_or_None


def _one_scene_tuple(scene_hw, i):
    if isinstance(scene_hw, (list, tuple)) and scene_hw and isinstance(scene_hw[0], (list, tuple)):
        return scene_hw[i]
    return scene_hw


def install_gp_rope(model):
    """Patch get_rope_index to rewrite only scene-image h/w positions."""
    if getattr(model, "_gp_rope_installed", False):
        return model
    orig = model.get_rope_index

    def patched(self, input_ids, image_grid_thw=None, video_grid_thw=None, second_per_grid_ts=None, attention_mask=None):
        position_ids, rope_deltas = orig(input_ids, image_grid_thw, video_grid_thw, second_per_grid_ts, attention_mask)
        scene_hw = getattr(self, "_gp_scene_hw", None)
        if scene_hw is None or image_grid_thw is None or input_ids is None or image_grid_thw.shape[0] == 0:
            return position_ids, rope_deltas
        h2, w2 = int(image_grid_thw[0, 1]) // 2, int(image_grid_thw[0, 2]) // 2
        n_scene = h2 * w2
        if n_scene <= 0:
            return position_ids, rope_deltas
        out = position_ids.float().clone()
        for b in range(input_ids.shape[0]):
            tup = _one_scene_tuple(scene_hw, b)
            if tup is None:
                continue
            h_vals, w_vals, valid = tup
            img_pos = (input_ids[b] == IMAGE_TOKEN_ID).nonzero(as_tuple=False).flatten()
            if img_pos.numel() < n_scene:
                continue
            scene = img_pos[:n_scene]
            h_vals = torch.as_tensor(h_vals, dtype=out.dtype, device=out.device)
            w_vals = torch.as_tensor(w_vals, dtype=out.dtype, device=out.device)
            valid = torch.as_tensor(valid, dtype=torch.bool, device=out.device)
            if h_vals.numel() != n_scene or w_vals.numel() != n_scene or valid.numel() != n_scene:
                raise ValueError("GP-RoPE scene length mismatch: got %d/%d/%d, expected %d" %
                                 (h_vals.numel(), w_vals.numel(), valid.numel(), n_scene))
            st_h = position_ids[1, b, scene].min().to(out.dtype)
            st_w = position_ids[2, b, scene].min().to(out.dtype)
            out[1, b, scene[valid]] = st_h + h_vals[valid]
            out[2, b, scene[valid]] = st_w + w_vals[valid]
        return out, rope_deltas

    model._gp_scene_hw = None
    model._gp_rope_orig = orig
    model.get_rope_index = MethodType(patched, model)
    model._gp_rope_installed = True
    return model
