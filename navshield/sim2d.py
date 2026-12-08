"""Lightweight 2D fallback simulator (proposal Section 9, third fallback).

Same arena layout, same 360-ray lidar (exact ray cast + Gaussian noise), same 19-dim
observation, actions, reward and collision rule as the Webots controller, with ideal
unicycle kinematics. It exists so Stage 2 can proceed if Webots ever blocks us, and as a
fast cross-check of the shared code. Interface follows Gymnasium: reset() / step()."""
import math
import random

import numpy as np

from .features import (build_observation, action_to_cmd, cmd_to_wheels, reward, scan_angles,
                       sectorize, wrap_angle)
from .geometry import clearance, dynamic_position, raycast, sample_free_point


class Sim2D:
    def __init__(self, cfg, layout, seed=0, lidar_noise=0.0043 * 3.5):
        self.cfg, self.layout = cfg, layout
        self.dt = 1.0 / cfg["control_hz"]
        self.angles = scan_angles(360)
        self.noise = lidar_noise
        self.seed = seed
        self.np_rng = np.random.default_rng(seed)
        self.t = 0.0
        self.episode = -1

    def _scan(self):
        x, y, th = self.pose
        ox = x + self.cfg["lidar_offset_x"] * math.cos(th)
        oy = y + self.cfg["lidar_offset_x"] * math.sin(th)
        dyn = [dynamic_position(d, self.t) for d in self.layout["dynamic"]]
        r = np.array([raycast(ox, oy, th + a, self.layout, dyn, self.cfg["lidar_max_range"]) for a in self.angles])
        r = r + self.np_rng.normal(0.0, self.noise, r.shape)
        return np.clip(r, 0.0, self.cfg["lidar_max_range"])

    def _clearance(self):
        x, y, th = self.pose
        bx = x + self.cfg["body_offset_x"] * math.cos(th)
        by = y + self.cfg["body_offset_x"] * math.sin(th)
        dyn = [dynamic_position(d, self.t) for d in self.layout["dynamic"]]
        return clearance(bx, by, self.layout, dyn) - self.cfg["robot_radius"]

    def reset(self, episode=None):
        self.episode = self.episode + 1 if episode is None else episode
        rng = random.Random(self.seed * 100003 + self.episode)  # same pairs as the Webots runs
        c = self.cfg
        sx, sy = sample_free_point(self.layout, rng, c["spawn_clearance"])
        sth = rng.uniform(-math.pi, math.pi)
        self.goal = sample_free_point(self.layout, rng, c["spawn_clearance"], (sx, sy), c["min_start_goal_dist"])
        self.pose = [sx, sy, sth]
        self.prev_action, self.steps = 2, 0
        self.d_prev = math.hypot(self.goal[0] - sx, self.goal[1] - sy)
        self.sectors = sectorize(self._scan(), self.angles, c["n_lidar_sectors"])
        return build_observation(self.sectors, self.pose, self.goal, self.prev_action, c)

    def step(self, action):
        c = self.cfg
        wl, wr = cmd_to_wheels(*action_to_cmd(action, c), c)
        v = c["wheel_radius"] * (wl + wr) / 2.0
        w = c["wheel_radius"] * (wr - wl) / c["axle_length"]
        x, y, th = self.pose
        self.pose = [x + v * self.dt * math.cos(th + w * self.dt / 2), y + v * self.dt * math.sin(th + w * self.dt / 2),
                     wrap_angle(th + w * self.dt)]
        self.t += self.dt
        self.steps += 1
        d = math.hypot(self.goal[0] - self.pose[0], self.goal[1] - self.pose[1])
        collided = self._clearance() < c["collision_clearance"]
        reached = (not collided) and d < c["goal_tolerance"]
        r = reward(self.d_prev, d, float(self.sectors.min()), reached, collided, c)
        self.d_prev, self.prev_action = d, action
        self.sectors = sectorize(self._scan(), self.angles, c["n_lidar_sectors"])
        obs = build_observation(self.sectors, self.pose, self.goal, action, c)
        truncated = self.steps >= c["max_steps"] and not (collided or reached)
        outcome = "collision" if collided else "goal" if reached else "timeout" if truncated else None
        return obs, r, collided or reached, truncated, {"outcome": outcome}
