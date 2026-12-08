"""Phase 1 Webots controller for the TurtleBot3 Burger (runs as a Supervisor).

Modes (environment variable NAVSHIELD_MODE):
  sensor_check  place the robot at fixed poses, compare every LDS-01 ray with an exact
                ray cast of the known arena, then drive a fixed command script and compare
                wheel odometry with ground truth.
  episodes      run NAVSHIELD_EPISODES full episodes of NAVSHIELD_POLICY (random | reactive)
                with seed NAVSHIELD_SEED and log every control step to NAVSHIELD_OUT.

The supervisor only does what a lab technician would: reset the robot, place the goal,
move the dynamic obstacles, and referee collisions/goal arrival from ground truth.
The policy sees only lidar + wheel odometry.
"""
import json
import math
import os
import random
import sys
import time

import numpy as np
from controller import Supervisor

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from navshield import load_config, load_layout  # noqa: E402
from navshield.features import (build_observation, action_to_cmd, clean_scan, cmd_to_wheels,  # noqa: E402
                                goal_polar, reward, scan_angles, sectorize, wrap_angle)
from navshield.geometry import clearance, dynamic_position, raycast, sample_free_point  # noqa: E402
from navshield.logger import RunLogger  # noqa: E402
from navshield.policies import make_policy  # noqa: E402


class Arena:
    def __init__(self):
        self.cfg = load_config()
        self.layout = load_layout()
        self.sup = Supervisor()
        self.dt_ms = int(self.sup.getBasicTimeStep())
        self.substeps = int(round(1000.0 / self.cfg["control_hz"] / self.dt_ms))
        self.record = bool(os.environ.get("NAVSHIELD_RECORD_DIR"))

        self.lidar = self.sup.getDevice("LDS-01")
        self.lidar.enable(self.dt_ms * self.substeps)
        self.lm = self.sup.getDevice("left wheel motor")
        self.rm = self.sup.getDevice("right wheel motor")
        for m in (self.lm, self.rm):
            m.setPosition(float("inf"))
            m.setVelocity(0.0)
        self.ls = self.sup.getDevice("left wheel sensor")
        self.rs = self.sup.getDevice("right wheel sensor")
        self.ls.enable(self.dt_ms)
        self.rs.enable(self.dt_ms)
        self.gyro = self.sup.getDevice("gyro")  # heading source, as on the real TurtleBot3 (IMU-fused odometry)
        if self.gyro and self.cfg.get("odom_heading", "gyro") == "gyro":
            self.gyro.enable(self.dt_ms)
        else:
            self.gyro = None
        if self.record:  # cosmetic: spin the LDS-01 turret in recorded videos
            for name, vel in (("LDS-01_main_motor", 30.0), ("LDS-01_secondary_motor", 60.0)):
                m = self.sup.getDevice(name)
                if m:
                    m.setPosition(float("inf"))
                    m.setVelocity(vel)

        self.robot = self.sup.getSelf()
        self.f_trans = self.robot.getField("translation")
        self.f_rot = self.robot.getField("rotation")
        self.goal_field = self.sup.getFromDef("GOAL").getField("translation")
        self.dyn_fields = [self.sup.getFromDef(d["name"]).getField("translation") for d in self.layout["dynamic"]]
        self.n_points = self.lidar.getHorizontalResolution()
        self.angles = scan_angles(self.n_points, self.lidar.getFov())
        self.odom = [0.0, 0.0, 0.0]
        self.enc = (0.0, 0.0)
        # Snapshot the robot's full state (wheel joints, lidar turret, contacts) once, and restore it
        # before every respawn. Teleporting alone left joint state from a crash in place, and ODE
        # occasionally turned that into NaN poses for the rest of the run.
        self.sup.step(self.dt_ms)
        self.robot.saveState("spawn")

    def pose_ok(self):
        return all(math.isfinite(v) for v in self.gt_pose())

    # ---- simulation plumbing -------------------------------------------------
    def dyn_positions(self):
        t = self.sup.getTime()
        return [dynamic_position(d, t) for d in self.layout["dynamic"]]

    def basic_step(self):
        for f, (x, y) in zip(self.dyn_fields, self.dyn_positions()):
            f.setSFVec3f([x, y, self.layout["height"] / 2.0])
        if self.sup.step(self.dt_ms) == -1:
            sys.exit(0)
        self._integrate_odometry()

    def control_step(self, wl, wr, referee=False):
        """Hold one action for 100 ms. With referee=True, contact is checked every 20 ms physics
        step and the robot is stopped the moment it touches, so it never ploughs into an obstacle."""
        self.lm.setVelocity(wl)
        self.rm.setVelocity(wr)
        for _ in range(self.substeps):
            self.basic_step()
            if referee and self.body_clearance(self.gt_pose()) < self.cfg["collision_clearance"]:
                self.lm.setVelocity(0.0)
                self.rm.setVelocity(0.0)
                return True
        return False

    def _integrate_odometry(self):
        l, r = self.ls.getValue(), self.rs.getValue()
        if not (math.isfinite(l) and math.isfinite(r)):
            return
        rad, L = self.cfg["wheel_radius"], self.cfg.get("odom_axle_length", self.cfg["axle_length"])
        dl, dr = rad * (l - self.enc[0]), rad * (r - self.enc[1])
        self.enc = (l, r)
        ds, dth = (dl + dr) / 2.0, (dr - dl) / L
        if self.gyro is not None:
            gz = self.gyro.getValues()[2]
            if math.isfinite(gz):
                dth = gz * self.dt_ms / 1000.0
        x, y, th = self.odom
        self.odom = [x + ds * math.cos(th + dth / 2.0), y + ds * math.sin(th + dth / 2.0), wrap_angle(th + dth)]

    def gt_pose(self):
        p = self.robot.getPosition()
        R = self.robot.getOrientation()
        return p[0], p[1], math.atan2(R[3], R[0])

    def place_robot(self, x, y, th):
        for attempt in range(2):
            self.lm.setVelocity(0.0)
            self.rm.setVelocity(0.0)
            self.robot.loadState("spawn")
            for m in (self.lm, self.rm):  # loadState restores position control; re-arm velocity control
                m.setPosition(float("inf"))
                m.setVelocity(0.0)
            self.f_trans.setSFVec3f([x, y, 0.0])
            self.f_rot.setSFRotation([0.0, 0.0, 1.0, th])
            self.robot.resetPhysics()
            for _ in range(2 * self.substeps):  # settle on the floor, get a fresh scan
                self.basic_step()
            if self.pose_ok():
                break
            print("[arena] non-finite pose after respawn; resetting physics", flush=True)
            self.sup.simulationResetPhysics()
        else:
            raise RuntimeError("physics did not recover after respawn")
        self.odom = list(self.gt_pose())
        self.enc = (self.ls.getValue(), self.rs.getValue())

    def scan(self):
        return clean_scan(self.lidar.getRangeImage(), self.cfg["lidar_max_range"])

    def body_clearance(self, pose):
        x, y, th = pose
        bx = x + self.cfg["body_offset_x"] * math.cos(th)
        by = y + self.cfg["body_offset_x"] * math.sin(th)
        return clearance(bx, by, self.layout, self.dyn_positions()) - self.cfg["robot_radius"]

    def expected_scan(self, pose):
        x, y, th = pose
        ox = x + self.cfg["lidar_offset_x"] * math.cos(th)
        oy = y + self.cfg["lidar_offset_x"] * math.sin(th)
        dyn = self.dyn_positions()
        return np.array([raycast(ox, oy, th + a, self.layout, dyn, self.cfg["lidar_max_range"]) for a in self.angles])


# ---- mode: sensor_check ------------------------------------------------------
def sensor_check(arena: Arena, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    poses = [(-1.5, 0.5, 0.0), (0.0, -1.0, math.pi / 2), (2.5, -2.0, math.pi), (-2.5, 2.5, -math.pi / 4),
             (0.6, 1.8, 2.3), (-0.2, -3.0, 0.4)]
    report = {"lidar": [], "devices": {
        "lidar_name": "LDS-01", "horizontal_resolution": arena.n_points, "fov_rad": arena.lidar.getFov(),
        "min_range": arena.lidar.getMinRange(), "max_range": arena.lidar.getMaxRange(),
        "basic_time_step_ms": arena.dt_ms, "control_period_ms": arena.dt_ms * arena.substeps}}
    scans = []
    for i, (x, y, th) in enumerate(poses):
        arena.place_robot(x, y, th)
        gt = arena.gt_pose()
        meas = arena.scan()
        exp = arena.expected_scan(gt)
        exp_rev = exp[::-1]  # the alternative ordering hypothesis (right-to-left)
        valid = (meas < arena.cfg["lidar_max_range"] - 1e-6) & (exp < arena.cfg["lidar_max_range"] - 1e-6)
        err = np.abs(meas - exp)[valid]
        err_rev = np.abs(meas - exp_rev)[valid]
        report["lidar"].append({
            "pose": [round(v, 3) for v in gt], "n_valid": int(valid.sum()),
            "mae_m": float(err.mean()), "median_abs_err_m": float(np.median(err)),
            "p95_abs_err_m": float(np.percentile(err, 95)), "frac_within_5cm": float((err < 0.05).mean()),
            "mae_if_order_reversed_m": float(err_rev.mean()),
            "front_measured_m": float(meas[arena.n_points // 2]), "front_expected_m": float(exp[arena.n_points // 2]),
        })
        for k in range(arena.n_points):
            scans.append((i, k, float(arena.angles[k]), float(meas[k]), float(exp[k])))
        print(f"[sensor_check] pose {i}: MAE {err.mean() * 100:.2f} cm over {valid.sum()} rays "
              f"(reversed-order MAE {err_rev.mean() * 100:.1f} cm)", flush=True)

    # odometry: a fixed open-loop script (straight, arc, spin, straight)
    arena.place_robot(-2.0, -0.5, 0.0)
    script = [(0.15, 0.0, 30), (0.15, 0.75, 20), (0.0, 1.5, 15), (0.15, -0.75, 25), (0.15, 0.0, 20)]
    trace = []
    for v, w, n in script:
        for _ in range(n):
            arena.control_step(*cmd_to_wheels(v, w, arena.cfg))
            g = arena.gt_pose()
            trace.append((arena.sup.getTime(), *arena.odom, *g))
    tr = np.array(trace)
    pos_err = np.hypot(tr[:, 1] - tr[:, 4], tr[:, 2] - tr[:, 5])
    path = float(np.sum(np.hypot(np.diff(tr[:, 4]), np.diff(tr[:, 5]))))
    report["odometry"] = {"duration_s": float(tr[-1, 0] - tr[0, 0]) + 0.1, "path_length_m": path,
                          "final_pos_err_m": float(pos_err[-1]), "max_pos_err_m": float(pos_err.max()),
                          "final_heading_err_rad": float(abs(wrap_angle(tr[-1, 3] - tr[-1, 6])))}
    print(f"[sensor_check] odometry: {path:.2f} m driven, final error {pos_err[-1] * 100:.1f} cm", flush=True)

    with open(os.path.join(out_dir, "sensor_check.json"), "w") as f:
        json.dump(report, f, indent=2)
    np.savetxt(os.path.join(out_dir, "scans.csv"), np.array(scans), delimiter=",",
               header="pose,index,bearing_rad,measured_m,expected_m", comments="")
    np.savetxt(os.path.join(out_dir, "odometry_trace.csv"), tr, delimiter=",",
               header="t,odom_x,odom_y,odom_th,gt_x,gt_y,gt_th", comments="")


# ---- mode: episodes ------------------------------------------------------------
def run_episodes(arena: Arena, policy_name, n_episodes, seed, out_dir):
    cfg = arena.cfg
    policy = make_policy(policy_name, cfg, seed)
    log = RunLogger(out_dir)
    t_wall = time.time()
    for ep in range(n_episodes):
        rng = random.Random(seed * 100003 + ep)  # same start/goal for every policy at a given seed
        sx, sy = sample_free_point(arena.layout, rng, cfg["spawn_clearance"])
        sth = rng.uniform(-math.pi, math.pi)
        gx, gy = sample_free_point(arena.layout, rng, cfg["spawn_clearance"], (sx, sy), cfg["min_start_goal_dist"])
        arena.goal_field.setSFVec3f([gx, gy, 0.002])
        arena.place_robot(sx, sy, sth)
        policy.reset()

        prev_action = 2
        gt = arena.gt_pose()
        d_prev = math.hypot(gx - gt[0], gy - gt[1])
        d0 = d_prev
        ret, path, min_clear, outcome = 0.0, 0.0, math.inf, "timeout"
        t0 = arena.sup.getTime()
        for step in range(cfg["max_steps"]):
            sectors = sectorize(arena.scan(), arena.angles, cfg["n_lidar_sectors"])
            pose_obs = arena.odom if cfg["goal_from"] == "odom" else gt
            obs = build_observation(sectors, pose_obs, (gx, gy), prev_action, cfg)
            action = policy.act(obs)
            v, w = action_to_cmd(action, cfg)
            touched = arena.control_step(*cmd_to_wheels(v, w, cfg), referee=True)

            if not arena.pose_ok():  # never log a broken physics state as data
                outcome = "sim_error"
                break
            gt_new = arena.gt_pose()
            path += math.hypot(gt_new[0] - gt[0], gt_new[1] - gt[1])
            gt = gt_new
            clear = arena.body_clearance(gt)
            min_clear = min(min_clear, clear)
            d_now = math.hypot(gx - gt[0], gy - gt[1])
            collided = touched or clear < cfg["collision_clearance"]
            reached = (not collided) and d_now < cfg["goal_tolerance"]
            r = reward(d_prev, d_now, float(sectors.min()), reached, collided, cfg)
            ret += r
            done = collided or reached or step == cfg["max_steps"] - 1
            gd, ga = goal_polar(pose_obs, (gx, gy))
            row = {"episode": ep, "step": step, "t": round(arena.sup.getTime() - t0, 3),
                   "sim_t": round(arena.sup.getTime(), 3),
                   "goal_dist": round(gd, 4), "goal_angle": round(ga, 4), "prev_action": prev_action,
                   "action": action, "v_cmd": v, "w_cmd": w, "reward": round(r, 4),
                   "min_range": round(float(sectors.min()), 4), "clearance": round(clear, 4),
                   "odom_x": round(arena.odom[0], 4), "odom_y": round(arena.odom[1], 4), "odom_th": round(arena.odom[2], 4),
                   "gt_x": round(gt[0], 4), "gt_y": round(gt[1], 4), "gt_th": round(gt[2], 4),
                   "goal_x": round(gx, 3), "goal_y": round(gy, 3), "collision": int(collided), "done": int(done)}
            for i in range(16):
                row[f"lidar_{i:02d}"] = round(float(sectors[i]), 4)
            log.step(row)
            prev_action, d_prev = action, d_now
            if collided:
                outcome = "collision"
                break
            if reached:
                outcome = "goal"
                break
        drift = math.hypot(arena.odom[0] - gt[0], arena.odom[1] - gt[1])
        log.episode({"episode": ep, "policy": policy_name, "seed": seed, "steps": step + 1, "outcome": outcome,
                     "return": round(ret, 3), "sim_time_s": round(arena.sup.getTime() - t0, 2),
                     "path_length_m": round(path, 3), "start_goal_dist_m": round(d0, 3),
                     "min_clearance_m": round(min_clear, 4), "final_goal_dist_m": round(d_now, 3),
                     "odom_drift_m": round(drift, 4)})
        print(f"[{policy_name}] ep {ep:3d}: {outcome:9s} steps {step + 1:3d} return {ret:8.2f} "
              f"(wall {time.time() - t_wall:6.1f} s)", flush=True)
    log.close()


if __name__ == "__main__":
    arena = Arena()
    mode = os.environ.get("NAVSHIELD_MODE", "episodes")
    out = os.environ.get("NAVSHIELD_OUT", os.path.join(ROOT, "results", "webots_" + mode))
    if mode == "sensor_check":
        sensor_check(arena, out)
    else:
        run_episodes(arena, os.environ.get("NAVSHIELD_POLICY", "reactive"),
                     int(os.environ.get("NAVSHIELD_EPISODES", "5")), int(os.environ.get("NAVSHIELD_SEED", "0")), out)
    arena.sup.simulationQuit(0)
