"""Webots side of the Phase 2 environment: the Phase 1 Arena plus randomised maps and
per-episode moving-obstacle timing (so every configuration meets the moving cylinders at
the same phase in a given episode: matched test conditions, TA feedback 3)."""
import math
import os
import random
import sys

import numpy as np
from controller import Supervisor

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from navshield import load_config  # noqa: E402
from navshield.features import clean_scan, scan_angles, sectorize, wrap_angle  # noqa: E402
from navshield.geometry import clearance, dynamic_position, sample_free_point  # noqa: E402
from navshield.maps import get_layout  # noqa: E402


class Arena:
    def __init__(self):
        self.cfg = load_config()
        self.layout = get_layout(0)
        self.sup = Supervisor()
        self.dt_ms = int(self.sup.getBasicTimeStep())
        self.substeps = int(round(1000.0 / self.cfg["control_hz"] / self.dt_ms))
        self.record = bool(os.environ.get("NAVSHIELD_RECORD_DIR"))
        self.fast = os.environ.get("NAVSHIELD_FASTSTEP", "1" if self.cfg.get("p2_fast_step") else "0") == "1"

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
        self.gyro = self.sup.getDevice("gyro")
        self.gyro.enable(self.dt_ms)
        if self.record:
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
        self.obs_nodes = {}
        for o in self.layout["boxes"][4:] + self.layout["cylinders"]:
            n = self.sup.getFromDef("OBS_" + o["name"].upper())
            self.obs_nodes[o["name"]] = (n.getField("translation"), n.getField("rotation"))
        self.n_points = self.lidar.getHorizontalResolution()
        self.angles = scan_angles(self.n_points, self.lidar.getFov())
        self.odom = [0.0, 0.0, 0.0]
        self.enc = (0.0, 0.0)
        self.ep_t0, self.ep_phase = 0.0, 0.0
        self.sup.step(self.dt_ms)
        self.robot.saveState("spawn")

    # ---- maps / episodes -----------------------------------------------------
    def set_map(self, map_id):
        self.layout = get_layout(map_id)
        h = self.layout["height"] / 2.0
        for o in self.layout["boxes"][4:] + self.layout["cylinders"]:
            ft, fr = self.obs_nodes[o["name"]]
            ft.setSFVec3f([o["x"], o["y"], h])
            if "yaw" in o:
                fr.setSFRotation([0.0, 0.0, 1.0, o["yaw"]])

    def begin_episode(self, seed, ep, pool, choose_map="cycle"):
        """Map, start pose, goal and moving-obstacle phase are a pure function of (seed, ep, pool)."""
        rng = random.Random(seed * 100003 + ep)
        map_id = pool[(seed * 7919 + ep) % len(pool)] if choose_map == "cycle" else rng.choice(pool)
        self.set_map(map_id)
        c = self.cfg
        sx, sy = sample_free_point(self.layout, rng, c["spawn_clearance"])
        sth = rng.uniform(-math.pi, math.pi)
        gx, gy = sample_free_point(self.layout, rng, c["spawn_clearance"], (sx, sy), c["min_start_goal_dist"])
        self.ep_phase = rng.uniform(0.0, 200.0)
        self.ep_t0 = self.sup.getTime()
        self.goal_field.setSFVec3f([gx, gy, 0.002])
        self.place_robot(sx, sy, sth)
        return map_id, (gx, gy)

    def begin_phase1_episode(self, seed, ep, phase1_t0):
        """Replay a Phase 1 episode on map 0 (TA comment 2, corridor case study): start pose and goal
        come from the Phase 1 generator (random.Random(seed * 100003 + ep), identical calls), and the
        moving-obstacle clock is set so that at the first control step it reads the Phase 1 sim time
        `phase1_t0` (Phase 1 drove the cylinders with absolute sim time)."""
        rng = random.Random(seed * 100003 + ep)
        self.set_map(0)
        c = self.cfg
        sx, sy = sample_free_point(self.layout, rng, c["spawn_clearance"])
        sth = rng.uniform(-math.pi, math.pi)
        gx, gy = sample_free_point(self.layout, rng, c["spawn_clearance"], (sx, sy), c["min_start_goal_dist"])
        settle_s = 2 * self.substeps * self.dt_ms / 1000.0            # place_robot runs 2 control periods
        self.ep_t0 = self.sup.getTime()
        self.ep_phase = phase1_t0 - settle_s
        self.goal_field.setSFVec3f([gx, gy, 0.002])
        self.place_robot(sx, sy, sth)
        return 0, (gx, gy)

    def dyn_time(self, t=None):
        return (self.sup.getTime() if t is None else t) - self.ep_t0 + self.ep_phase

    def dyn_positions(self, dyn_t=None):
        t = self.dyn_time() if dyn_t is None else dyn_t
        return [dynamic_position(d, t) for d in self.layout["dynamic"]]

    # ---- simulation plumbing (as Phase 1) -----------------------------------
    def pose_ok(self):
        return all(math.isfinite(v) for v in self.gt_pose())

    def basic_step(self):
        for f, (x, y) in zip(self.dyn_fields, self.dyn_positions()):
            f.setSFVec3f([x, y, self.layout["height"] / 2.0])
        if self.sup.step(self.dt_ms) == -1:
            sys.exit(0)
        self._integrate_odometry()

    def control_step(self, wl, wr):
        """Hold one command for 100 ms; stop at the first 20 ms physics step with contact.

        With cfg p2_fast_step the controller hands Webots the whole 100 ms in one call (Webots
        still integrates physics at 20 ms internally). This removes four controller<->simulator
        round trips per control step, which dominate wall time when many instances run in
        parallel; contact is then refereed once per control step (Webots' own collision
        response keeps the body from passing through an obstacle in between)."""
        self.lm.setVelocity(wl)
        self.rm.setVelocity(wr)
        if self.fast:
            period = self.dt_ms * self.substeps
            for f, (x, y) in zip(self.dyn_fields, self.dyn_positions(self.dyn_time(self.sup.getTime() + period / 1000.0))):
                f.setSFVec3f([x, y, self.layout["height"] / 2.0])
            if self.sup.step(period) == -1:
                sys.exit(0)
            self._integrate_odometry(period)
            if self.body_clearance(self.gt_pose()) < self.cfg["collision_clearance"]:
                self.lm.setVelocity(0.0)
                self.rm.setVelocity(0.0)
                return True
            return False
        for _ in range(self.substeps):
            self.basic_step()
            if self.body_clearance(self.gt_pose()) < self.cfg["collision_clearance"]:
                self.lm.setVelocity(0.0)
                self.rm.setVelocity(0.0)
                return True
        return False

    def _integrate_odometry(self, period_ms=None):
        l, r = self.ls.getValue(), self.rs.getValue()
        if not (math.isfinite(l) and math.isfinite(r)):
            return
        rad = self.cfg["wheel_radius"]
        dl, dr = rad * (l - self.enc[0]), rad * (r - self.enc[1])
        self.enc = (l, r)
        ds = (dl + dr) / 2.0
        dth = (dr - dl) / self.cfg["odom_axle_length"]
        gz = self.gyro.getValues()[2]
        if math.isfinite(gz):
            dth = gz * (period_ms or self.dt_ms) / 1000.0
        x, y, th = self.odom
        self.odom = [x + ds * math.cos(th + dth / 2.0), y + ds * math.sin(th + dth / 2.0), wrap_angle(th + dth)]

    def gt_pose(self):
        p = self.robot.getPosition()
        R = self.robot.getOrientation()
        return p[0], p[1], math.atan2(R[3], R[0])

    def place_robot(self, x, y, th):
        for _attempt in range(2):
            self.lm.setVelocity(0.0)
            self.rm.setVelocity(0.0)
            self.robot.loadState("spawn")
            for m in (self.lm, self.rm):
                m.setPosition(float("inf"))
                m.setVelocity(0.0)
            self.f_trans.setSFVec3f([x, y, 0.0])
            self.f_rot.setSFRotation([0.0, 0.0, 1.0, th])
            self.robot.resetPhysics()
            for _ in range(2 * self.substeps):
                self.basic_step()
            if self.pose_ok():
                break
            print("[arena] non-finite pose after respawn; resetting physics", flush=True)
            self.sup.simulationResetPhysics()
        else:
            raise RuntimeError("physics did not recover after respawn")
        self.odom = list(self.gt_pose())
        self.enc = (self.ls.getValue(), self.rs.getValue())

    def sectors(self):
        scan = clean_scan(self.lidar.getRangeImage(), self.cfg["lidar_max_range"])
        return sectorize(scan, self.angles, self.cfg["n_lidar_sectors"])

    def body_clearance(self, pose, dyn=None):
        x, y, th = pose
        bx = x + self.cfg["body_offset_x"] * math.cos(th)
        by = y + self.cfg["body_offset_x"] * math.sin(th)
        return clearance(bx, by, self.layout, self.dyn_positions() if dyn is None else dyn) - self.cfg["robot_radius"]
