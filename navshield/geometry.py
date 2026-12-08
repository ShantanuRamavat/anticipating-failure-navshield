"""Ground-truth 2D geometry of the arena, used for collision checks and spawn sampling.

The layout JSON is written by scripts/generate_world.py together with the .wbt file,
so the geometry the supervisor checks against is exactly the geometry Webots simulates."""
import math
import random


def _dist_to_box(px, py, b):
    # oriented rectangle: centre (x, y), size (sx, sy), yaw
    c, s = math.cos(-b["yaw"]), math.sin(-b["yaw"])
    lx = c * (px - b["x"]) - s * (py - b["y"])
    ly = s * (px - b["x"]) + c * (py - b["y"])
    dx = max(abs(lx) - b["sx"] / 2.0, 0.0)
    dy = max(abs(ly) - b["sy"] / 2.0, 0.0)
    return math.hypot(dx, dy)


def _dist_to_cyl(px, py, cx, cy, r):
    return max(math.hypot(px - cx, py - cy) - r, 0.0)


def clearance(px, py, layout, dyn_positions=None):
    """Distance from point (px, py) to the nearest obstacle surface (metres)."""
    best = math.inf
    for b in layout["boxes"]:
        best = min(best, _dist_to_box(px, py, b))
    for c in layout["cylinders"]:
        best = min(best, _dist_to_cyl(px, py, c["x"], c["y"], c["r"]))
    if dyn_positions is not None:
        for d, (dx, dy) in zip(layout["dynamic"], dyn_positions):
            best = min(best, _dist_to_cyl(px, py, dx, dy, d["r"]))
    return best


def dynamic_position(d, t):
    """Kinematic back-and-forth motion of a dynamic cylinder at sim time t (s)."""
    ax, ay, bx, by = d["a"][0], d["a"][1], d["b"][0], d["b"][1]
    length = math.hypot(bx - ax, by - ay)
    period = 2.0 * length / d["speed"]
    phase = ((t + d["phase"] * period) % period) / period
    u = 2.0 * phase if phase < 0.5 else 2.0 - 2.0 * phase
    return ax + u * (bx - ax), ay + u * (by - ay)


def sample_free_point(layout, rng: random.Random, min_clear, avoid=None, min_avoid=0.0, tries=2000):
    half = layout["half_size"]
    for _ in range(tries):
        x = rng.uniform(-half + min_clear, half - min_clear)
        y = rng.uniform(-half + min_clear, half - min_clear)
        if clearance(x, y, layout) < min_clear:
            # also stay clear of every dynamic cylinder's whole sweep
            continue
        if any(_dist_to_segment(x, y, d) < d["r"] + min_clear for d in layout["dynamic"]):
            continue
        if avoid is not None and math.hypot(x - avoid[0], y - avoid[1]) < min_avoid:
            continue
        return x, y
    raise RuntimeError("could not sample a free point")


def _ray_box(ox, oy, ux, uy, b):
    c, s = math.cos(-b["yaw"]), math.sin(-b["yaw"])
    lx = c * (ox - b["x"]) - s * (oy - b["y"])
    ly = s * (ox - b["x"]) + c * (oy - b["y"])
    dx = c * ux - s * uy
    dy = s * ux + c * uy
    tmin, tmax = -math.inf, math.inf
    for o, d, h in ((lx, dx, b["sx"] / 2.0), (ly, dy, b["sy"] / 2.0)):
        if abs(d) < 1e-12:
            if abs(o) > h:
                return math.inf
            continue
        t1, t2 = (-h - o) / d, (h - o) / d
        tmin, tmax = max(tmin, min(t1, t2)), min(tmax, max(t1, t2))
    if tmax < max(tmin, 0.0):
        return math.inf
    return tmin if tmin >= 0 else math.inf


def _ray_circle(ox, oy, ux, uy, cx, cy, r):
    fx, fy = ox - cx, oy - cy
    b = fx * ux + fy * uy
    c = fx * fx + fy * fy - r * r
    disc = b * b - c
    if disc < 0:
        return math.inf
    t = -b - math.sqrt(disc)
    return t if t >= 0 else math.inf


def raycast(ox, oy, angle, layout, dyn_positions=None, max_range=3.5):
    """Exact 2D ray cast against the layout: distance to first hit, capped at max_range."""
    ux, uy = math.cos(angle), math.sin(angle)
    best = max_range
    for b in layout["boxes"]:
        best = min(best, _ray_box(ox, oy, ux, uy, b))
    for c in layout["cylinders"]:
        best = min(best, _ray_circle(ox, oy, ux, uy, c["x"], c["y"], c["r"]))
    if dyn_positions is not None:
        for d, (dx, dy) in zip(layout["dynamic"], dyn_positions):
            best = min(best, _ray_circle(ox, oy, ux, uy, dx, dy, d["r"]))
    return best


def _dist_to_segment(px, py, d):
    ax, ay, bx, by = d["a"][0], d["a"][1], d["b"][0], d["b"][1]
    vx, vy = bx - ax, by - ay
    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / (vx * vx + vy * vy)))
    return math.hypot(px - (ax + t * vx), py - (ay + t * vy))
