"""Observation, action and reward definitions (proposal Section 7).

Observation (19-dim):
    16 lidar sectors (min-pooled, normalised by 3.5 m)  -> [0, 1]
    distance to goal (normalised by arena diagonal)     -> [0, 1]
    heading error to goal (normalised by pi)            -> [-1, 1]
    previous action index (normalised by n_actions - 1) -> [0, 1]
"""
import math

import numpy as np

ARENA_DIAG = 8.0 * math.sqrt(2.0)


def wrap_angle(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def scan_angles(n_points, fov=2.0 * math.pi):
    """Bearing (rad, CCW+, 0 = robot forward) of each Webots lidar point.

    Webots orders a lidar scan from left (+fov/2) to right (-fov/2)."""
    return np.array([fov / 2.0 - i * fov / n_points for i in range(n_points)])


def clean_scan(ranges, max_range):
    r = np.asarray(ranges, dtype=np.float64)
    r = np.where(np.isfinite(r), r, max_range)
    return np.clip(r, 0.0, max_range)


def sectorize(ranges, angles, n_sectors=16):
    """Min-pool a full 360 deg scan into n_sectors bins.

    Sector 0 is centred on the robot's forward axis; sectors go counter-clockwise,
    so sector 4 = left, 8 = behind, 12 = right (for 16 sectors). Min-pooling keeps
    the closest return in each bin, which is the safety-relevant one."""
    width = 2.0 * math.pi / n_sectors
    idx = np.floor(((angles + width / 2.0) % (2.0 * math.pi)) / width).astype(int) % n_sectors
    out = np.full(n_sectors, np.inf)
    np.minimum.at(out, idx, ranges)
    return out


def goal_polar(pose, goal):
    x, y, th = pose
    dx, dy = goal[0] - x, goal[1] - y
    return math.hypot(dx, dy), wrap_angle(math.atan2(dy, dx) - th)


def build_observation(sectors_m, pose, goal, prev_action, cfg):
    d, a = goal_polar(pose, goal)
    n_actions = len(cfg["angular_speeds"])
    obs = np.concatenate([
        np.asarray(sectors_m) / cfg["lidar_max_range"],
        [min(d / ARENA_DIAG, 1.0), a / math.pi, prev_action / (n_actions - 1)],
    ]).astype(np.float32)
    return obs


def action_to_cmd(action, cfg):
    return cfg["linear_speed"], cfg["angular_speeds"][action]


def cmd_to_wheels(v, w, cfg):
    """Differential-drive inverse kinematics with curvature-preserving saturation.

    The Burger's wheels top out at 6.67 rad/s (0.22 m/s). The proposal's hard turns
    (0.15 m/s, 1.5 rad/s) ask for 8.2 rad/s on the outer wheel, so both wheels are
    scaled down together: the turn radius is kept, the speed drops."""
    r, L, wmax = cfg["wheel_radius"], cfg["axle_length"], cfg["max_wheel_speed"]
    wl = (v - w * L / 2.0) / r
    wr = (v + w * L / 2.0) / r
    scale = max(1.0, abs(wl) / wmax, abs(wr) / wmax)
    return wl / scale, wr / scale


def reward(d_prev, d_now, d_min, reached, collided, cfg):
    rc = cfg["reward"]
    r = rc["progress_gain"] * (d_prev - d_now) - rc["step_penalty"]
    r -= rc["proximity_gain"] * max(0.0, rc["proximity_dist"] - d_min)
    if reached:
        r += rc["goal_bonus"]
    if collided:
        r += rc["collision_penalty"]
    return r
