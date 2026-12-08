"""GAR-V and GAR-H: geometry-aware vertical and attention-aware horizontal resampling."""
import ast
import json
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from gar.height_map import load_scene

OUT_W, OUT_H = 672, 364
SKY_H = 24
Z_FAR = 300.0
IMAGE_TOKEN_ID = 151655
from pathlib import Path
REPO = str(Path(__file__).resolve().parents[1])
IMG_POOL = os.environ.get("METRICROAD_IMAGE_POOL", os.path.join(REPO, "external", "images"))
ID_BOX = os.path.join(REPO, "data/MetricRoadVQA/id_box_map.json")

_CACHE = {}
_FONT = None
_ID_BOX_MAP = None
_TEXT_W = {}
_TWO_PLANE_PARAMS = {}


def _ground_z(stem, H0):
    intr, n, d0, _ = load_scene(stem)
    _fx, fy, _cx, cy = intr
    v = np.arange(H0, dtype=np.float64)
    dy = (v - cy) / fy
    denom = n[1] * dy + n[2]
    z = np.full(H0, np.nan, dtype=np.float64)
    ok = np.abs(denom) > 1e-9
    t = np.empty(H0, dtype=np.float64)
    t[ok] = -d0 / denom[ok]
    ok &= t > 0
    z[ok] = t[ok]
    return z


def _solve_scale(raw, target):
    if raw.max() <= 0:
        return 0.0, np.zeros_like(raw)
    hi = 1.0
    for _ in range(80):                                  # capped sum saturates at (raw>0).sum(); never spin forever
        if np.minimum(1.0, hi * raw).sum() >= target:
            break
        hi *= 2.0
    else:
        s = (raw > 0).astype(np.float64)
        return float("inf"), s
    lo = 0.0
    for _ in range(60):
        mid = (lo + hi) * 0.5
        if np.minimum(1.0, mid * raw).sum() < target:
            lo = mid
        else:
            hi = mid
    return hi, np.minimum(1.0, hi * raw)


def _smooth_profile(p, sigma):
    if sigma <= 0:
        return p
    rad = max(1, int(np.ceil(3.0 * sigma)))
    x = np.arange(-rad, rad + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / float(sigma)) ** 2)
    k /= k.sum()
    return np.convolve(np.pad(p, (rad, rad), mode="edge"), k, mode="valid")


def _profile_warp_map(profile, in_len, out_len, floor, sigma, coord_key, inverse_key):
    """Turn a 1D attention marginal into a monotone CDF resampling map."""
    p = np.asarray(profile, dtype=np.float64).reshape(-1)
    if p.size == 0:
        raise ValueError("attention profile must not be empty")
    p = np.nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0)
    if p.sum() <= 0:
        p = np.full(p.size, 1.0 / p.size, dtype=np.float64)
    else:
        p = p / p.sum()
    p = _smooth_profile(p, sigma)
    p = np.maximum(p, float(floor) * (1.0 / p.size))
    p = p / p.sum()

    centers = (np.arange(p.size, dtype=np.float64) + 0.5) * (float(in_len) / p.size)
    source = np.arange(in_len, dtype=np.float64) + 0.5
    raw = np.interp(source, centers, p, left=p[0], right=p[-1])
    K, s = _solve_scale(raw, out_len)
    x_edges = np.concatenate([[0.0], np.cumsum(s)])
    inverse = np.interp(np.arange(out_len + 1, dtype=np.float64), x_edges,
                        np.arange(in_len + 1, dtype=np.float64))
    return {coord_key: x_edges[1:].astype(np.float32),
            inverse_key: inverse.astype(np.float32),
            "x_edges": x_edges.astype(np.float32),
            "profile": p.astype(np.float32), "K": K,
            "in_len": in_len, "out_len": out_len}


def gar_h(profile24, W0=1920, out_w=OUT_W, floor=0.5, sigma=1.5):
    """GAR-H: smooth and regularize column attention, then allocate horizontal pixels."""
    p = np.asarray(profile24, dtype=np.float64).reshape(-1)
    if p.size != 24:
        raise ValueError("profile24 must have length 24")
    out = _profile_warp_map(p, W0, out_w, floor, sigma, "x_of_u", "u_of_x")
    out["W0"] = W0
    out["out_w"] = out_w
    return out


def vwarp_map(profile13, H0=1080, out_h=OUT_H, floor=0.5, sigma=1.5):
    """Attention-only vertical map used by the AttWarp-VH baseline."""
    p = np.asarray(profile13, dtype=np.float64).reshape(-1)
    if p.size != 13:
        raise ValueError("profile13 must have length 13")
    out = _profile_warp_map(p, H0, out_h, floor, sigma, "w_of_v", "v_of_w")
    out["H0"] = H0
    out["out_h"] = out_h
    return out


def gar_v(stem, H0=1080, W0=1920, shape="logz"):
    """GAR-V: allocate vertical pixels from camera calibration and ground-plane depth."""
    key = (stem, H0, W0, shape)
    if key in _CACHE:
        return _CACHE[key]

    z = _ground_z(stem, H0)
    valid = np.isfinite(z) & (z <= Z_FAR)
    hits = np.flatnonzero(valid)
    if len(hits) == 0:
        w = np.linspace(0.0, OUT_H, H0, dtype=np.float32)
        v = np.linspace(0.0, H0 - 1, OUT_H, dtype=np.float32)
        out = dict(w_of_v=w, v_of_w=v, v_far=H0, sky_h=OUT_H, K=0.0,
                   z_of_v=z.astype(np.float32), H0=H0, W0=W0,
                   out_h=OUT_H, out_w=OUT_W)
        _CACHE[key] = out
        return out

    v_far = int(hits[0])
    ground_n = H0 - v_far
    target = OUT_H - SKY_H
    if ground_n < target:
        sky_h = OUT_H - ground_n
        s = np.ones(ground_n, dtype=np.float64)
        K = float("inf")
    else:
        sky_h = SKY_H
        gz = z[v_far:]
        if shape == "logz":
            raw = np.abs(np.gradient(gz)) / np.maximum(gz, 1e-6)
        elif shape == "linearz":
            raw = np.abs(np.gradient(gz))
        elif shape == "invz":
            raw = np.abs(np.gradient(gz)) / (np.maximum(gz, 1e-6) ** 2)
        else:
            raise ValueError("unknown warp shape: %s" % shape)
        raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
        K, s = _solve_scale(raw, target)

    w = np.empty(H0, dtype=np.float64)
    if v_far > 0:
        w[:v_far] = np.linspace(0.0, sky_h, v_far)
    w[v_far:] = sky_h + np.cumsum(s)
    # The inverse array samples the continuous output coordinate [0, OUT_H].
    wg = np.linspace(0.0, OUT_H, OUT_H)
    v_of_w = np.interp(wg, w, np.arange(H0, dtype=np.float64))

    out = dict(w_of_v=w.astype(np.float32), v_of_w=v_of_w.astype(np.float32),
               v_far=v_far, sky_h=float(sky_h), K=K,
               z_of_v=z.astype(np.float32), H0=H0, W0=W0,
               out_h=OUT_H, out_w=OUT_W)
    _CACHE[key] = out
    return out


def warp_image(img_pil, wm):
    """Horizontal: PIL anti-aliased resize. Vertical: exact box average over each output row's
    source span (integral trick) — compression ratios reach 4-5x here and 2-tap bilinear aliases."""
    im = img_pil.convert("RGB").resize((OUT_W, wm["H0"]), Image.LANCZOS)
    arr = np.asarray(im, dtype=np.float32)
    H = arr.shape[0]
    w = np.asarray(wm["w_of_v"], dtype=np.float64)
    vb = np.interp(np.arange(OUT_H + 1, dtype=np.float64), w, np.arange(H, dtype=np.float64))
    vb = np.clip(vb, 0, H)
    cs = np.concatenate([np.zeros((1,) + arr.shape[1:], np.float64), np.cumsum(arr, 0)], 0)
    ib = np.floor(vb).astype(np.int64)
    fb = (vb - ib)[:, None, None]
    pref = cs[ib] + arr[np.clip(ib, 0, H - 1)] * fb      # fractional prefix integral at each boundary
    span = np.maximum(vb[1:] - vb[:-1], 1e-6)[:, None, None]
    out = (pref[1:] - pref[:-1]) / span
    return Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8), "RGB")


def _axis_resample(arr, bounds, out_len, axis):
    b = np.asarray(bounds, dtype=np.float64)
    if b.size != out_len + 1:
        raise ValueError("bounds length must be out_len + 1")
    arr = arr.astype(np.float32, copy=False)
    if axis == 1:
        n = arr.shape[1]
        b = np.clip(b, 0, n)
        ib = np.floor(b).astype(np.int64)
        fb = (b - ib).astype(np.float32)[None, :, None]
        cs = np.concatenate([np.zeros((arr.shape[0], 1, arr.shape[2]), np.float32),
                             np.cumsum(arr, axis=1, dtype=np.float32)], axis=1)
        pref = cs[:, np.clip(ib, 0, n), :] + arr[:, np.clip(ib, 0, n - 1), :] * fb
        span = np.maximum(b[1:] - b[:-1], 1e-6).astype(np.float32)[None, :, None]
        return (pref[:, 1:, :] - pref[:, :-1, :]) / span
    if axis == 0:
        n = arr.shape[0]
        b = np.clip(b, 0, n)
        ib = np.floor(b).astype(np.int64)
        fb = (b - ib).astype(np.float32)[:, None, None]
        cs = np.concatenate([np.zeros((1,) + arr.shape[1:], np.float32),
                             np.cumsum(arr, axis=0, dtype=np.float32)], axis=0)
        pref = cs[np.clip(ib, 0, n)] + arr[np.clip(ib, 0, n - 1)] * fb
        span = np.maximum(b[1:] - b[:-1], 1e-6).astype(np.float32)[:, None, None]
        return (pref[1:] - pref[:-1]) / span
    arr = np.moveaxis(arr, axis, 0)
    n = arr.shape[0]
    b = np.clip(b, 0, n)
    cs = np.concatenate([np.zeros((1,) + arr.shape[1:], np.float32),
                         np.cumsum(arr, axis=0, dtype=np.float32)], 0)
    ib = np.floor(b).astype(np.int64)
    fb = (b - ib).reshape((b.size,) + (1,) * (arr.ndim - 1))
    pref = cs[np.clip(ib, 0, n)] + arr[np.clip(ib, 0, n - 1)] * fb.astype(np.float32)
    span = np.maximum(b[1:] - b[:-1], 1e-6).astype(np.float32).reshape((out_len,) + (1,) * (arr.ndim - 1))
    out = (pref[1:] - pref[:-1]) / span
    return np.moveaxis(out, 0, axis)


def _map_bounds(m, coord_key, out_len, n):
    if m is None:
        return np.linspace(0.0, n, out_len + 1, dtype=np.float64)
    inv_key = "u_of_x" if coord_key == "x_of_u" else "v_of_w"
    inv = m.get(inv_key)
    if inv is not None and len(inv) == out_len + 1:
        return np.asarray(inv, dtype=np.float64)
    coord = np.asarray(m[coord_key], dtype=np.float64)
    return np.interp(np.arange(out_len + 1, dtype=np.float64), coord,
                     np.arange(n, dtype=np.float64))


def warp_image2(img_pil, vmap_or_None, hmap):
    arr = np.asarray(img_pil.convert("RGB"), dtype=np.float32)
    H, W = arr.shape[:2]
    xb = _map_bounds(hmap, "x_of_u", OUT_W, W)
    if vmap_or_None is None:
        try:
            cv2 = __import__("cv2")
            arr = cv2.resize(arr, (W, OUT_H), interpolation=cv2.INTER_AREA)
            arr = _axis_resample(arr, xb, OUT_W, axis=1)
            return Image.fromarray(np.clip(arr + 0.5, 0, 255).astype(np.uint8), "RGB")
        except Exception:
            pass
    yb = _map_bounds(vmap_or_None, "w_of_v", OUT_H, H)
    arr = _axis_resample(arr, xb, OUT_W, axis=1)
    arr = _axis_resample(arr, yb, OUT_H, axis=0)
    return Image.fromarray(np.clip(arr + 0.5, 0, 255).astype(np.uint8), "RGB")


def warp_box(box, wm):
    if isinstance(box, str):
        box = ast.literal_eval(box)
    x1, y1, x2, y2 = [float(v) for v in box]
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    H0, W0 = wm["H0"], wm["W0"]
    ys = np.arange(H0, dtype=np.float32)
    w = wm["w_of_v"]
    return [x1 * OUT_W / W0, float(np.interp(y1, ys, w)),
            x2 * OUT_W / W0, float(np.interp(y2, ys, w))]


def warp_box2(box, vmap_or_None, hmap):
    if isinstance(box, str):
        box = ast.literal_eval(box)
    x1, y1, x2, y2 = [float(v) for v in box]
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    H0 = vmap_or_None["H0"] if vmap_or_None is not None else 1080
    W0 = hmap.get("W0", 1920)
    if "x_edges" in hmap:
        xs = np.arange(W0 + 1, dtype=np.float64)
        xe = np.asarray(hmap["x_edges"], dtype=np.float64)
        ox1, ox2 = float(np.interp(x1, xs, xe)), float(np.interp(x2, xs, xe))
    else:
        xs = np.arange(W0, dtype=np.float64)
        ox1 = float(np.interp(x1, xs, hmap["x_of_u"]))
        ox2 = float(np.interp(x2, xs, hmap["x_of_u"]))
    if vmap_or_None is None:
        oy1, oy2 = y1 * OUT_H / H0, y2 * OUT_H / H0
    else:
        ys = np.arange(H0, dtype=np.float32)
        w = vmap_or_None["w_of_v"]
        oy1, oy2 = float(np.interp(y1, ys, w)), float(np.interp(y2, ys, w))
    return [ox1, oy1, ox2, oy2]


def attn_row_col_profiles(inputs, attentions, gh2=13, gw2=24):
    if attentions is None or len(attentions) == 0:
        raise RuntimeError("output_attentions=True returned no attention tensors")
    pos = (inputs["input_ids"][0] == IMAGE_TOKEN_ID).nonzero(as_tuple=False).flatten()
    if int(pos.numel()) != gh2 * gw2:
        raise RuntimeError("expected %d image tokens, got %d" % (gh2 * gw2, int(pos.numel())))
    torch = __import__("torch")
    att = torch.stack(attentions)
    if att.ndim != 5 or att.shape[1] != 1 or att.shape[-1] != att.shape[-2]:
        raise RuntimeError("unexpected attention tensor shape: %s" % (tuple(att.shape),))
    last = att[len(att) // 2:, 0, :, -1, :].mean(dim=(0, 1))
    a = last[pos].float().detach().cpu().numpy().reshape(gh2, gw2)
    row, col = a.sum(1), a.sum(0)
    row = row / max(float(row.sum()), 1e-12)
    col = col / max(float(col.sum()), 1e-12)
    return row.astype(np.float32), col.astype(np.float32)


def attn_col_profile(inputs, attentions, gh2=13, gw2=24):
    return attn_row_col_profiles(inputs, attentions, gh2, gw2)[1]


def _id_box_map():
    global _ID_BOX_MAP
    if _ID_BOX_MAP is None:
        with open(ID_BOX) as f:
            _ID_BOX_MAP = json.load(f)
    return _ID_BOX_MAP


def original_scene_path(marked_image_path, split=None):
    stem = os.path.splitext(os.path.basename(marked_image_path))[0]
    if split is None:
        parts = marked_image_path.split(os.sep)
        split = parts[parts.index("marked") + 1] if "marked" in parts else "val"
    return os.path.join(IMG_POOL, split + "_img", stem + ".jpg")


def render_gar_scene(marked_image_path, split, profile24, use_vwarp=False, floor=0.5, sigma=1.5):
    stem = os.path.splitext(os.path.basename(marked_image_path))[0]
    src = original_scene_path(marked_image_path, split)
    vmap = gar_v(stem) if use_vwarp else None
    hmap = gar_h(profile24, floor=floor, sigma=sigma)
    with Image.open(src) as im:
        warped = warp_image2(im, vmap, hmap)
    rel = os.path.relpath(marked_image_path, REPO)
    boxes = _id_box_map().get(rel, {})
    out_boxes = {num: warp_box2(box, vmap, hmap) for num, box in boxes.items()}
    return draw_som(warped, out_boxes), hmap


def render_attwarp_scene(marked_image_path, split, row_profile13, col_profile24, floor=0.5, sigma=1.5):
    """AttWarp-VH: question attention controls both axes, without calibration."""
    src = original_scene_path(marked_image_path, split)
    with Image.open(src) as im:
        vmap = vwarp_map(row_profile13, H0=im.height, out_h=OUT_H, floor=floor, sigma=sigma)
        hmap = gar_h(col_profile24, W0=im.width, out_w=OUT_W, floor=floor, sigma=sigma)
        warped = warp_image2(im, vmap, hmap)
    rel = os.path.relpath(marked_image_path, REPO)
    boxes = _id_box_map().get(rel, {})
    out_boxes = {num: warp_box2(box, vmap, hmap) for num, box in boxes.items()}
    return draw_som(warped, out_boxes), vmap, hmap


def fovea_sd_maps(prior_path, H0=1080, W0=1920, out_h=OUT_H, out_w=OUT_W):
    """Load the frozen FOVEA-SD spatial prior and turn its KDE marginals into CDF maps.

    The prior is fitted only from training-image boxes by
    ``scripts/build_fovea_sd_prior.py``.  It is intentionally image- and
    question-independent at inference time.
    """
    data = np.load(prior_path)
    row = np.asarray(data["row_density"], dtype=np.float64)
    col = np.asarray(data["col_density"], dtype=np.float64)
    vmap = _profile_warp_map(row, H0, out_h, floor=0.0, sigma=0.0,
                             coord_key="w_of_v", inverse_key="v_of_w")
    hmap = _profile_warp_map(col, W0, out_w, floor=0.0, sigma=0.0,
                             coord_key="x_of_u", inverse_key="u_of_x")
    vmap.update(H0=H0, out_h=out_h)
    hmap.update(W0=W0, out_w=out_w)
    return vmap, hmap


def render_fovea_sd_scene(marked_image_path, split, prior_path):
    """Render a FOVEA-SD image using a frozen dataset-level spatial prior."""
    src = original_scene_path(marked_image_path, split)
    with Image.open(src) as im:
        vmap, hmap = fovea_sd_maps(prior_path, H0=im.height, W0=im.width)
        warped = warp_image2(im, vmap, hmap)
    # Boxes are used only to restore the benchmark's numbered visual prompts.
    rel = os.path.relpath(marked_image_path, REPO)
    boxes = _id_box_map().get(rel, {})
    out_boxes = {num: warp_box2(box, vmap, hmap) for num, box in boxes.items()}
    return draw_som(warped, out_boxes), vmap, hmap


def _two_plane_params(prior_path):
    params = _TWO_PLANE_PARAMS.get(prior_path)
    if params is None:
        with open(prior_path) as f:
            params = json.load(f)
        required = ("theta_bottom_deg", "theta_top_deg", "alpha_bottom", "alpha_top",
                    "p_bottom", "p_top", "lambda_bottom")
        missing = [key for key in required if key not in params]
        if missing:
            raise ValueError("bad two-plane prior %s: missing %s" % (prior_path, missing))
        _TWO_PLANE_PARAMS[prior_path] = params
    return params


def _two_plane_vanishing_point(stem, H0, W0):
    """Road-direction VP from the calibrated ground-plane horizon."""
    (fx, fy, cx, cy), n, _d0, _boxes = load_scene(stem)
    if abs(float(n[1])) < 1e-8:
        vy = H0 * 0.35
    else:
        vy = cy - fy * float(n[2]) / float(n[1])
    return float(np.clip(cx, -W0, 2 * W0)), float(np.clip(vy, -H0, 2 * H0))


def _two_plane_saliency(stem, H0, W0, params, scale=1.0):
    """Reproduce the official CuboidLayerGlobal saliency construction in NumPy.

    Its global theta/alpha/p parameters define a bottom ground-plane and a
    top-plane homography around the per-image vanishing point.  We use the
    paper's separable-grid setting afterwards, matching its released config.
    """
    try:
        cv2 = __import__("cv2")
    except ImportError as exc:
        raise RuntimeError("Two-Plane rendering requires OpenCV (cv2)") from exc
    h = max(8, int(round(H0 * scale)))
    w = max(8, int(round(W0 * scale)))
    vx, vy = _two_plane_vanishing_point(stem, H0, W0)
    vx *= w / float(W0)
    vy *= h / float(H0)

    def plane(theta_deg, alpha, p, bottom):
        theta = np.deg2rad(float(theta_deg))
        tan_theta = np.tan(theta)
        if abs(tan_theta) < 1e-6:
            raise ValueError("two-plane theta must not be a multiple of 180 degrees")
        p_left = np.array([0.0, vy + vx / tan_theta], dtype=np.float32)
        p_right = np.array([w - 1.0, vy + (w - 1.0 - vx) / tan_theta], dtype=np.float32)
        p1 = float(alpha) * p_left + (1.0 - float(alpha)) * np.array([vx, vy], dtype=np.float32)
        p2 = float(alpha) * p_right + (1.0 - float(alpha)) * np.array([vx, vy], dtype=np.float32)
        if bottom:
            src = np.stack((p1, p2, [w - 1.0, h - 1.0], [0.0, h - 1.0])).astype(np.float32)
        else:
            src = np.stack(([0.0, 0.0], [w - 1.0, 0.0], p2, p1)).astype(np.float32)
        dst = np.array([[0.0, 0.0], [w - 1.0, 0.0], [w - 1.0, h - 1.0], [0.0, h - 1.0]], dtype=np.float32)
        # Official code obtains M from dst -> src and samples its exponential base map with it.
        M = cv2.getPerspectiveTransform(dst, src)
        base = np.exp(float(p) * ((h - np.arange(h, dtype=np.float32))[:, None] / h - 1.0))
        return cv2.warpPerspective(base, M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                   borderMode=cv2.BORDER_REPLICATE)

    bottom = plane(params["theta_bottom_deg"], params["alpha_bottom"], params["p_bottom"], True)
    top = plane(params["theta_top_deg"], params["alpha_top"], params["p_top"], False)
    return np.maximum(bottom + (1.0 - float(params["lambda_bottom"])) * top, 1e-12)


def two_plane_maps(stem, H0=1080, W0=1920, prior_path=None):
    if prior_path is None:
        prior_path = os.path.join(REPO, "data/MetricRoadVQA/two_plane_prior.json")
    params = _two_plane_params(prior_path)
    key = ("two-plane", stem, H0, W0, prior_path,
           tuple(sorted((k, str(v)) for k, v in params.items() if k != "metadata")))
    if key in _CACHE:
        return _CACHE[key]
    # The saliency is constructed at 1/8 resolution; only its axis marginals
    # are consumed by the paper's separable sampler, so this is exact up to
    # rasterization while keeping per-sample preprocessing lightweight.
    saliency = _two_plane_saliency(stem, H0, W0, params, scale=0.125)
    vmap = _profile_warp_map(saliency.sum(axis=1), H0, OUT_H, floor=0.0, sigma=0.0,
                             coord_key="w_of_v", inverse_key="v_of_w")
    hmap = _profile_warp_map(saliency.sum(axis=0), W0, OUT_W, floor=0.0, sigma=0.0,
                             coord_key="x_of_u", inverse_key="u_of_x")
    vmap.update(H0=H0, out_h=OUT_H)
    hmap.update(W0=W0, out_w=OUT_W)
    _CACHE[key] = (vmap, hmap)
    return vmap, hmap


def render_two_plane_scene(marked_image_path, split, prior_path):
    """Render the frozen two-plane perspective-prior baseline for Qwen."""
    stem = os.path.splitext(os.path.basename(marked_image_path))[0]
    src = original_scene_path(marked_image_path, split)
    with Image.open(src) as im:
        vmap, hmap = two_plane_maps(stem, H0=im.height, W0=im.width, prior_path=prior_path)
        warped = warp_image2(im, vmap, hmap)
    rel = os.path.relpath(marked_image_path, REPO)
    boxes = _id_box_map().get(rel, {})
    out_boxes = {num: warp_box2(box, vmap, hmap) for num, box in boxes.items()}
    return draw_som(warped, out_boxes), vmap, hmap


def _font():
    global _FONT
    if _FONT is None:
        try:
            _FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 12)
        except Exception:
            _FONT = ImageFont.load_default()
    return _FONT


def draw_som(img_pil, boxes):
    im = img_pil.convert("RGB")
    dr = ImageDraw.Draw(im)
    f = _font()
    W, H = im.size
    for num in sorted(boxes, key=lambda x: int(x)):
        x1, y1, x2, y2 = [float(v) for v in boxes[num]]
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1
        x1 = max(0, min(W - 1, int(round(x1))))
        x2 = max(0, min(W - 1, int(round(x2))))
        y1 = max(0, min(H - 1, int(round(y1))))
        y2 = max(0, min(H - 1, int(round(y2))))
        dr.rectangle([x1, y1, x2, y2], outline=(255, 40, 40), width=2)
        tag = str(num)
        tw = _TEXT_W.get(tag)
        if tw is None:
            try:
                bb = dr.textbbox((0, 0), tag, font=f)
                tw = bb[2] - bb[0]
            except Exception:
                tw = 7 * len(tag)
            _TEXT_W[tag] = tw
        th = 14
        ly = max(0, y1 - th)
        dr.rectangle([x1, ly, min(W - 1, x1 + tw + 6), ly + th], fill=(255, 40, 40))
        dr.text((x1 + 3, ly), tag, fill=(255, 255, 255), font=f)
    return im
