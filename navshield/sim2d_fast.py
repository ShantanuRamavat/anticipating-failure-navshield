"""Vectorised 2D twin of the Phase 2 Webots environment, used only to *pre-train* the
Stage-1 DQN (Phase 2 issue: from-scratch DQN in Webots learned too slowly; mitigation =
pre-train here, then fine-tune in Webots). Everything that defines the task is shared:

  * maps            navshield.maps.get_layout (the same 71 maps and split as Webots)
  * episodes        start / goal / moving-obstacle phase drawn exactly like p2arena.Arena.begin_episode
  * observation     navshield.features.build_observation (16 min-pooled sectors of a 360-ray scan)
  * actions, reward navshield.features.action_to_cmd / cmd_to_wheels / reward
  * collision rule  body clearance < collision_clearance, with the same body offset

Differences from Webots (all set in cfg["sim2d_pretrain"]): ideal unicycle kinematics with
the *effective* wheel base fitted in the Phase 1 sensor check (models the 10-11 % turn slip),
optional random scaling of v / w per episode (domain randomisation), Gaussian lidar noise
with the LDS-01 sigma, and a ray cast that is exact instead of physics-engine based.
The original navshield/sim2d.py (Phase 1 fallback) is left unchanged."""
import math
import random

import numpy as np

from .features import action_to_cmd, build_observation, cmd_to_wheels, reward, scan_angles, sectorize, wrap_angle
from .geometry import dynamic_position, sample_free_point


def _box_arrays(layout):
    b = layout["boxes"]
    return (np.array([o["x"] for o in b]), np.array([o["y"] for o in b]), np.array([o["sx"] / 2 for o in b]),
            np.array([o["sy"] / 2 for o in b]), np.array([o["yaw"] for o in b]))


class FastSim2D:
    def __init__(self, cfg, get_layout, pool, seed=0):
        self.cfg, self.get_layout, self.pool = cfg, get_layout, list(pool)
        self.pc = cfg["sim2d_pretrain"]
        self.dt = 1.0 / cfg["control_hz"]
        self.angles = scan_angles(360)
        self.seed = seed
        self.np_rng = np.random.default_rng(seed + 12345)
        self._cache = {}

    # ---- geometry ------------------------------------------------------------
    def _map(self, map_id):
        if map_id not in self._cache:
            lay = self.get_layout(map_id)
            bx, by, hx, hy, yaw = _box_arrays(lay)
            cyl = lay["cylinders"]
            self._cache[map_id] = dict(lay=lay, bx=bx, by=by, hx=hx, hy=hy, c=np.cos(-yaw), s=np.sin(-yaw),
                                       cx=np.array([o["x"] for o in cyl]), cy=np.array([o["y"] for o in cyl]),
                                       cr=np.array([o["r"] for o in cyl]))
        return self._cache[map_id]

    def _circles(self):
        m = self.m
        dyn = [dynamic_position(d, self.dyn_t) for d in m["lay"]["dynamic"]]
        cx = np.concatenate([m["cx"], [p[0] for p in dyn]])
        cy = np.concatenate([m["cy"], [p[1] for p in dyn]])
        cr = np.concatenate([m["cr"], [d["r"] for d in m["lay"]["dynamic"]]])
        return cx, cy, cr

    def _raycast(self, ox, oy, th):
        m, R = self.m, self.cfg["lidar_max_range"]
        a = th + self.angles
        ux, uy = np.cos(a)[None, :], np.sin(a)[None, :]
        # oriented boxes (slab method), shape (n_boxes, n_rays)
        c, s = m["c"][:, None], m["s"][:, None]
        lx = (c * (ox - m["bx"][:, None]) - s * (oy - m["by"][:, None]))
        ly = (s * (ox - m["bx"][:, None]) + c * (oy - m["by"][:, None]))
        dx, dy = c * ux - s * uy, s * ux + c * uy
        with np.errstate(divide="ignore", invalid="ignore"):
            hx, hy = m["hx"][:, None], m["hy"][:, None]
            t1x, t2x = (-hx - lx) / dx, (hx - lx) / dx
            t1y, t2y = (-hy - ly) / dy, (hy - ly) / dy
        tminx = np.where(np.abs(dx) < 1e-12, np.where(np.abs(lx) <= hx, -np.inf, np.inf), np.minimum(t1x, t2x))
        tmaxx = np.where(np.abs(dx) < 1e-12, np.where(np.abs(lx) <= hx, np.inf, -np.inf), np.maximum(t1x, t2x))
        tminy = np.where(np.abs(dy) < 1e-12, np.where(np.abs(ly) <= hy, -np.inf, np.inf), np.minimum(t1y, t2y))
        tmaxy = np.where(np.abs(dy) < 1e-12, np.where(np.abs(ly) <= hy, np.inf, -np.inf), np.maximum(t1y, t2y))
        tmin, tmax = np.maximum(tminx, tminy), np.minimum(tmaxx, tmaxy)
        hit = (tmax >= np.maximum(tmin, 0.0)) & (tmin >= 0)
        best = np.where(hit, tmin, np.inf).min(axis=0)
        # cylinders (static + moving)
        cx, cy, cr = self._circles()
        fx, fy = (ox - cx)[:, None], (oy - cy)[:, None]
        b = fx * ux + fy * uy
        cc = fx * fx + fy * fy - (cr ** 2)[:, None]
        disc = b * b - cc
        t = -b - np.sqrt(np.maximum(disc, 0.0))
        tc = np.where((disc >= 0) & (t >= 0), t, np.inf).min(axis=0)
        return np.minimum(np.minimum(best, tc), R)

    def _clearance(self):
        x, y, th = self.pose
        px = x + self.cfg["body_offset_x"] * math.cos(th)
        py = y + self.cfg["body_offset_x"] * math.sin(th)
        m = self.m
        lx = m["c"] * (px - m["bx"]) - m["s"] * (py - m["by"])
        ly = m["s"] * (px - m["bx"]) + m["c"] * (py - m["by"])
        db = np.hypot(np.maximum(np.abs(lx) - m["hx"], 0.0), np.maximum(np.abs(ly) - m["hy"], 0.0)).min()
        cx, cy, cr = self._circles()
        dc = np.maximum(np.hypot(px - cx, py - cy) - cr, 0.0).min()
        return min(db, dc) - self.cfg["robot_radius"]

    def _sectors(self):
        x, y, th = self.pose
        ox = x + self.cfg["lidar_offset_x"] * math.cos(th)
        oy = y + self.cfg["lidar_offset_x"] * math.sin(th)
        r = self._raycast(ox, oy, th)
        r = r + self.np_rng.normal(0.0, self.pc["lidar_noise"], r.shape)
        r = np.clip(r, 0.0, self.cfg["lidar_max_range"])
        return sectorize(r, self.angles, self.cfg["n_lidar_sectors"])

    # ---- episodes ------------------------------------------------------------
    def reset(self, ep, choose_map="random"):
        """Same draws as p2arena.Arena.begin_episode(seed, ep, pool, choose_map)."""
        seed, pool, c = self.seed, self.pool, self.cfg
        rng = random.Random(seed * 100003 + ep)
        map_id = pool[(seed * 7919 + ep) % len(pool)] if choose_map == "cycle" else rng.choice(pool)
        self.m = self._map(map_id)
        lay = self.m["lay"]
        sx, sy = sample_free_point(lay, rng, c["spawn_clearance"])
        sth = rng.uniform(-math.pi, math.pi)
        self.goal = sample_free_point(lay, rng, c["spawn_clearance"], (sx, sy), c["min_start_goal_dist"])
        self.dyn_t = rng.uniform(0.0, 200.0)
        self.pose = [sx, sy, sth]
        lo, hi = self.pc["w_scale"]
        self.w_scale = self.np_rng.uniform(lo, hi)
        lo, hi = self.pc["v_scale"]
        self.v_scale = self.np_rng.uniform(lo, hi)
        self.map_id, self.steps, self.prev_action = map_id, 0, 2
        self.d_prev = math.hypot(self.goal[0] - sx, self.goal[1] - sy)
        self.sectors = self._sectors()
        return build_observation(self.sectors, self.pose, self.goal, self.prev_action, c)

    def step(self, action):
        c = self.cfg
        wl, wr = cmd_to_wheels(*action_to_cmd(action, c), c)
        v = c["wheel_radius"] * (wl + wr) / 2.0 * self.v_scale
        w = c["wheel_radius"] * (wr - wl) / c["odom_axle_length"] * self.w_scale
        x, y, th = self.pose
        self.pose = [x + v * self.dt * math.cos(th + w * self.dt / 2), y + v * self.dt * math.sin(th + w * self.dt / 2),
                     wrap_angle(th + w * self.dt)]
        self.dyn_t += self.dt
        self.steps += 1
        d = math.hypot(self.goal[0] - self.pose[0], self.goal[1] - self.pose[1])
        collided = self._clearance() < c["collision_clearance"]
        reached = (not collided) and d < c["goal_tolerance"]
        self.sectors = self._sectors()
        # d_min from the scan after the action, as in the Phase 2 Webots controller
        r = reward(self.d_prev, d, float(self.sectors.min()), reached, collided, c)
        self.d_prev, self.prev_action = d, action
        obs = build_observation(self.sectors, self.pose, self.goal, action, c)
        truncated = self.steps >= c["max_steps"] and not (collided or reached)
        outcome = "collision" if collided else "goal" if reached else "timeout" if truncated else None
        return obs, r, collided or reached, truncated, {"outcome": outcome}
