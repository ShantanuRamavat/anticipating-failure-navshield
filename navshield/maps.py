"""Randomised arena maps (proposal Week 3) and the train / validation / test map split.

Map 0 is the fixed Phase 1 arena. Map m >= 1 keeps the perimeter, the three moving
cylinders and every obstacle's size, but re-places the 3 interior walls, 6 boxes and
6 cylinders at random poses drawn from a generator seeded by m. A map is accepted only if
  * every obstacle surface is >= min_gap from every other obstacle and the perimeter,
  * every obstacle stays clear of the moving cylinders' tracks,
  * the free space the robot can stand on is one connected region (>= 97 %).
Splitting data by map id (TA feedback 1) means no obstacle arrangement, and therefore no
overlapping lidar window, is shared between the training and test sets."""
import copy
import math
import random
from functools import lru_cache

import numpy as np

from .geometry import _dist_to_segment, clearance


def _boundary_points(o, n=28):
    if "r" in o:
        return [(o["x"] + o["r"] * math.cos(a), o["y"] + o["r"] * math.sin(a))
                for a in np.linspace(0, 2 * math.pi, n, endpoint=False)]
    c, s = math.cos(o["yaw"]), math.sin(o["yaw"])
    hx, hy = o["sx"] / 2.0, o["sy"] / 2.0
    pts = []
    k = max(4, n // 4)
    for u in np.linspace(-1, 1, k):
        for lx, ly in ((u * hx, -hy), (u * hx, hy), (-hx, u * hy), (hx, u * hy)):
            pts.append((o["x"] + c * lx - s * ly, o["y"] + s * lx + c * ly))
    return pts


def _extent(o):
    return o["r"] if "r" in o else 0.5 * math.hypot(o["sx"], o["sy"])


def _as_layout(base, boxes, cyls):
    lay = dict(base)
    lay["boxes"], lay["cylinders"] = boxes, cyls
    return lay


def _gap_ok(cand, base, boxes, cyls, min_gap):
    """Surface-to-surface gap between the candidate and everything already placed."""
    lay = _as_layout(base, boxes, cyls)
    pts = _boundary_points(cand)
    if min(clearance(x, y, lay) for x, y in pts) < min_gap:
        return False
    one = _as_layout(base, [cand] if "sx" in cand else [], [cand] if "r" in cand else [])
    for o in boxes + cyls:
        if min(clearance(x, y, one) for x, y in _boundary_points(o)) < min_gap:
            return False
    for d in base["dynamic"]:
        if min(_dist_to_segment(x, y, d) for x, y in pts) < d["r"] + min_gap:
            return False
    return True


def _connected_free_fraction(lay, robot_r=0.105, margin=0.03, step=0.1):
    half = lay["half_size"]
    xs = np.arange(-half + step / 2, half, step)
    free = np.array([[clearance(x, y, lay) > robot_r + margin for y in xs] for x in xs])
    n_free = int(free.sum())
    if n_free == 0:
        return 0.0, 0.0
    seen = np.zeros_like(free)
    best = 0
    for i0, j0 in zip(*np.nonzero(free)):
        if seen[i0, j0]:
            continue
        stack, size = [(i0, j0)], 0
        seen[i0, j0] = True
        while stack:
            i, j = stack.pop()
            size += 1
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                a, b = i + di, j + dj
                if 0 <= a < len(xs) and 0 <= b < len(xs) and free[a, b] and not seen[a, b]:
                    seen[a, b] = True
                    stack.append((a, b))
        best = max(best, size)
    return n_free / free.size, best / n_free


def random_layout(base, map_id, min_gap=0.45, tries=400):
    rng = random.Random(1_000_003 * map_id + 17)
    n_walls = base["n_walls"]
    perimeter = base["boxes"][:4]
    movable_boxes = base["boxes"][4:]          # 3 interior walls then 6 boxes
    movable_cyls = base["cylinders"]
    half = base["half_size"]
    for _ in range(50):
        boxes, cyls = list(copy.deepcopy(perimeter)), []
        ok = True
        # largest first so the hard-to-place walls get room
        order = sorted([("b", o) for o in movable_boxes] + [("c", o) for o in movable_cyls],
                       key=lambda t: -_extent(t[1]))
        for kind, proto in order:
            for _t in range(tries):
                o = dict(proto)
                e = _extent(o)
                o["x"] = rng.uniform(-half + e + 0.05, half - e - 0.05)
                o["y"] = rng.uniform(-half + e + 0.05, half - e - 0.05)
                if kind == "b":
                    is_wall = proto["name"].startswith("inner")
                    o["yaw"] = rng.choice([0.0, math.pi / 2]) if is_wall else rng.uniform(0, math.pi)
                if _gap_ok(o, base, boxes, cyls, min_gap):
                    (boxes if kind == "b" else cyls).append(o)
                    break
            else:
                ok = False
                break
        if not ok:
            continue
        # restore the canonical object order so DEF names line up with the world file
        by_name = {o["name"]: o for o in boxes + cyls}
        lay = dict(base)
        lay["boxes"] = [by_name[o["name"]] for o in base["boxes"]]
        lay["cylinders"] = [by_name[o["name"]] for o in base["cylinders"]]
        lay["n_walls"] = n_walls
        frac, conn = _connected_free_fraction(lay)
        if conn >= 0.97:
            lay["map_id"] = map_id
            lay["free_fraction"] = round(frac, 3)
            return lay
    raise RuntimeError(f"could not build map {map_id}")


@lru_cache(maxsize=1)
def _all_maps():
    import json
    import os
    from . import PROJECT_ROOT
    with open(os.path.join(PROJECT_ROOT, "worlds", "maps_p2.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def get_layout(map_id):
    """Layout dict for map `map_id` (0 = Phase 1 arena), as written by
    `python scripts/generate_world.py --phase2` (deterministic in map_id)."""
    return _all_maps()[str(int(map_id))]


def split_maps(cfg, split):
    lo, hi = cfg["maps"][split]
    return list(range(lo, hi + 1))
