"""Dense per-token height-above-ground for Rope3D roadside images.

Motivation (BEVHeight, CVPR'23): on roadside cameras the depth difference between an
object and the ground collapses with distance, but height-above-ground does NOT. And
metric depth factorises exactly as

    depth = f(calibration + ground plane,  height-above-ground y)

Calibration supplies the free part; y in [0, ~4m] is the bounded residual a network
must predict. This module renders the GT y (from the 3D boxes) so we can probe whether
ViT features carry it.

Geometry (verified in-repo):
  * P2 has zero translation terms -> fx,fy,cx,cy = p2[0],p2[5],p2[2],p2[6]
  * denorm gives a UNIT normal n and offset d0; signed height of P is  n.P + d0
    (camera origin -> +6.94 m, i.e. n points UP; 3D-box bottom centres give ~0)
  * KITTI box vertical axis is -y_cam, which is ~12 deg off n, so a box of height h
    has its top face at n.P+d0 ~ 0.978*h. We take the true n.P+d0, not h.
"""
import math
import os

import numpy as np

CALIB_ROOT = os.environ.get("ROPE3D_ROOT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "external", "Rope3D"))
SKY, GROUND, OBJECT = 0, 1, 2

_CACHE = {}


def load_scene(stem):
    """(fx,fy,cx,cy), unit normal n, d0, list of 3D boxes."""
    if stem in _CACHE:
        return _CACHE[stem]
    p2 = None
    with open(os.path.join(CALIB_ROOT, "calib", stem + ".txt")) as f:
        for line in f:
            if line.startswith("P2:"):
                p2 = [float(x) for x in line.split()[1:]]
                break
    if p2 is None or len(p2) != 12:
        raise ValueError("bad P2 in %s" % stem)
    if max(abs(p2[3]), abs(p2[7]), abs(p2[11])) > 1e-6:
        raise ValueError("P2 has non-zero translation; pinhole shortcut invalid")
    intr = (p2[0], p2[5], p2[2], p2[6])

    plane = [float(x) for x in open(os.path.join(CALIB_ROOT, "denorm", stem + ".txt")).read().split()[:4]]
    n = np.array(plane[:3], dtype=np.float64)
    nn = np.linalg.norm(n)
    n, d0 = n / nn, plane[3] / nn                       # normalise so height = n.P + d0

    boxes = []
    for line in open(os.path.join(CALIB_ROOT, "label_2", stem + ".txt")):
        t = line.split()
        if len(t) < 15:
            continue
        h, w, l = float(t[8]), float(t[9]), float(t[10])
        loc = np.array([float(t[11]), float(t[12]), float(t[13])], dtype=np.float64)
        ry = float(t[14])
        if l <= 0 or loc[2] <= 0:                        # same filter as build_rope3d_qa.prep()
            continue
        c, s = math.cos(ry), math.sin(ry)
        ax = np.array([c, 0.0, -s])                      # KITTI roty: length axis
        az = np.array([s, 0.0, c])                       # width axis
        ay = np.array([0.0, -1.0, 0.0])                  # up (box frame)
        boxes.append(dict(centre=loc + ay * (h / 2.0),
                          axes=np.stack([ax, ay, az]),
                          ext=np.array([l / 2.0, h / 2.0, w / 2.0]),
                          z=loc[2], h=h, loc=loc))
    out = (intr, n, d0, boxes)
    _CACHE[stem] = out
    return out


def _ray_obb(d, box):
    """Slab test. Ray is t*d from the camera origin. Returns entry t>0 or None."""
    p = box["centre"]
    tmin, tmax = -np.inf, np.inf
    for k in range(3):
        a = box["axes"][k]
        e = float(a @ p)
        f = float(a @ d)
        if abs(f) < 1e-9:
            if -e - box["ext"][k] > 0 or -e + box["ext"][k] < 0:
                return None
            continue
        t1 = (e - box["ext"][k]) / f
        t2 = (e + box["ext"][k]) / f
        if t1 > t2:
            t1, t2 = t2, t1
        tmin, tmax = max(tmin, t1), min(tmax, t2)
        if tmin > tmax:
            return None
    return tmin if tmin > 0 else (tmax if tmax > 0 else None)


def _cast(u, v, intr, n, d0, boxes):
    """One ray -> (kind, height, depth_z)."""
    fx, fy, cx, cy = intr
    d = np.array([(u - cx) / fx, (v - cy) / fy, 1.0])
    best_t, best = None, None
    for b in boxes:
        t = _ray_obb(d, b)
        if t is not None and (best_t is None or t < best_t):
            best_t, best = t, b
    if best_t is not None:
        P = best_t * d
        return OBJECT, float(n @ P + d0), float(P[2])
    denom = float(n @ d)                                  # ground: n.(t d) + d0 = 0
    if abs(denom) < 1e-9:
        return SKY, float("nan"), float("nan")
    t = -d0 / denom
    if t <= 0:
        return SKY, float("nan"), float("nan")
    return GROUND, 0.0, float(t * d[2])


def height_map_tokens(stem, gh2, gw2, W0, H0, sub=2):
    """Per-LLM-token height above ground. Returns (height[gh2*gw2], kind[gh2*gw2], depth[...])."""
    intr, n, d0, boxes = load_scene(stem)
    hgt = np.zeros(gh2 * gw2, np.float32)
    kind = np.zeros(gh2 * gw2, np.int8)
    dep = np.zeros(gh2 * gw2, np.float32)
    for r in range(gh2):
        for c in range(gw2):
            hs, ks, ds = [], [], []
            for i in range(sub):                          # sub x sub rays inside the token footprint
                for j in range(sub):
                    u = (c + (j + 0.5) / sub) * W0 / gw2
                    v = (r + (i + 0.5) / sub) * H0 / gh2
                    k, y, z = _cast(u, v, intr, n, d0, boxes)
                    ks.append(k)
                    if k != SKY:
                        hs.append(y)
                        ds.append(z)
            idx = r * gw2 + c
            k = max(set(ks), key=ks.count)                # majority kind
            kind[idx] = k
            hgt[idx] = np.median(hs) if hs else np.nan
            dep[idx] = np.median(ds) if ds else np.nan
    return hgt, kind, dep


def depth_from_height(u, v, y, intr, n, d0):
    """The identity the module rests on: pixel + calib + height -> metric depth."""
    fx, fy, cx, cy = intr
    d = np.array([(u - cx) / fx, (v - cy) / fy, 1.0])
    denom = float(n @ d)
    if abs(denom) < 1e-9:
        return None
    t = (y - d0) / denom                                  # n.(t d) + d0 = y
    return None if t <= 0 else float(t * d[2])
