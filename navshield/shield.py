"""Runtime safety shield (proposal Section 7, TA feedback 3).

One `Shield` class implements the override for *both* detectors, so the learned shield
and the distance-threshold shield share exactly the same recovery action, durations and
release logic; they differ only in the trigger signal:

  LearnedDetector   p = predictor(window of the last T steps, proposed command last);
                    triggered when p > tau
  DistanceDetector  d = min lidar range over the front sectors; triggered when d < d_thr

Recovery: stop (v = 0) and rotate at recovery_w away from the bearing of the closest
lidar return; the direction is latched for the whole intervention.
Release (hysteresis): once the override has been held for >= min_hold_steps AND the
trigger has been false for clear_steps consecutive steps (evaluated on the policy's
current proposal), control returns to the policy; an intervention never lasts longer
than max_hold_steps.
"""
import collections
import math

import numpy as np


# ---- predictor input: one row per control step = 16 lidar sectors + (v, w) --------------------
def window_row(sectors_m, v, w, cfg):
    s = np.asarray(sectors_m, np.float32) / cfg["lidar_max_range"]
    return np.concatenate([s, [v / cfg["linear_speed"], w / max(abs(x) for x in cfg["angular_speeds"])]]
                          ).astype(np.float32)


class WindowBuffer:
    """Past executed rows. window(cur) = last T-1 executed rows + the candidate row, padded at the
    start of an episode by repeating the oldest row (identical to the offline dataset builder)."""

    def __init__(self, T):
        self.T = T
        self.rows = collections.deque(maxlen=max(T - 1, 1))

    def reset(self):
        self.rows.clear()

    def window(self, cur_row):
        past = list(self.rows)[-(self.T - 1):] if self.T > 1 else []
        rows = past + [cur_row]
        while len(rows) < self.T:
            rows.insert(0, rows[0])
        return np.stack(rows)

    def push(self, executed_row):
        if self.T > 1:
            self.rows.append(executed_row)


def recovery_turn(sectors_m):
    """+1 = rotate left (CCW), -1 = rotate right. Sector 0 is forward, sectors increase CCW."""
    s = np.asarray(sectors_m)
    n = len(s)
    i = int(np.argmin(s))
    if 0 < i < n // 2:
        return -1      # closest return on the left -> turn right
    if i > n // 2:
        return +1      # closest return on the right -> turn left
    return +1 if s[1:n // 2].mean() >= s[n // 2 + 1:].mean() else -1


# ---- detectors -----------------------------------------------------------------------------
class LearnedDetector:
    kind = "learned"

    def __init__(self, scorer, tau):
        self.scorer, self.tau = scorer, tau

    def __call__(self, window, sectors_m):
        p = float(self.scorer(window))
        return p, p > self.tau


class DistanceDetector:
    kind = "distance"

    def __init__(self, d_thr, sectors):
        self.d, self.idx = d_thr, list(sectors)

    def __call__(self, window, sectors_m):
        d = float(np.min(np.asarray(sectors_m)[self.idx]))
        return d, d < self.d


class MinRiskRecovery:
    """Alternative recovery (Phase 2 mitigation, corridor case study): while the override is active,
    execute the candidate command with the lowest predicted collision risk, scored by the learned
    predictor on the current window with the candidate as the newest row. Candidates are the policy's
    5 actions at linear_speed plus rotate-in-place left / right -- the commands seen in training
    (stopping dead is not, so it is not a candidate). Used identically by every detector, so the
    shields still share one recovery action."""

    def __init__(self, scorer, cfg):
        self.scorer, self.cfg = scorer, cfg
        v, wr = cfg["linear_speed"], cfg["shield"]["recovery_w"]
        self.cands = [(v, w) for w in cfg["angular_speeds"]] + [(0.0, wr), (0.0, -wr)]

    def __call__(self, window, sectors_m):
        best, best_p = None, math.inf
        for v, w in self.cands:
            win = window.copy()
            win[-1] = window_row(sectors_m, v, w, self.cfg)
            p = float(self.scorer(win))
            if p < best_p:
                best, best_p = (v, w), p
        return best


class Shield:
    def __init__(self, detector, cfg, recovery=None):
        """recovery: None = stop and rotate away from the closest return (default, Phase 2 sweep);
        a MinRiskRecovery instance = lowest-risk candidate command (same for every detector)."""
        self.det = detector
        self.recovery = recovery
        sc = cfg["shield"]
        self.w_rec = sc["recovery_w"]
        self.min_hold, self.clear_need, self.max_hold = sc["min_hold_steps"], sc["clear_steps"], sc["max_hold_steps"]
        self.reset()

    def reset(self):
        self.active, self.hold, self.clear, self.turn = False, 0, 0, 0

    def filter(self, window, sectors_m, v_prop, w_prop):
        """Returns (v, w, info). `window` must end with the *proposed* command."""
        score, trig = self.det(window, sectors_m)
        onset = False
        if self.active:
            self.hold += 1
            self.clear = 0 if trig else self.clear + 1
            if (self.hold >= self.min_hold and self.clear >= self.clear_need) or self.hold >= self.max_hold:
                self.active = False
        elif trig:
            self.active, self.hold, self.clear, onset = True, 0, 0, True
            self.turn = recovery_turn(sectors_m)
        info = {"score": score, "triggered": trig, "active": self.active, "onset": onset}
        if self.active:
            if self.recovery is not None:
                v, w = self.recovery(window, sectors_m)
                return v, w, info
            return 0.0, self.turn * self.w_rec, info
        return v_prop, w_prop, info


def make_detector(spec, cfg):
    """spec: 'none' | 'distance:<d>' | 'learned:<model_path>:<tau>'."""
    if spec in (None, "", "none"):
        return None
    kind, _, rest = spec.partition(":")
    if kind == "distance":
        return DistanceDetector(float(rest), cfg["shield"]["front_sectors"])
    if kind == "learned":
        path, _, tau = rest.rpartition(":")
        from .predictor import load_scorer
        return LearnedDetector(load_scorer(path), float(tau))
    raise ValueError(spec)


def would_collide(pose, v, w, layout, dyn_fn, t0, cfg, n_steps):
    """Counterfactual oracle for false-positive accounting: would the robot touch an obstacle
    within n_steps control steps if the proposed (v, w) were held? (exact geometry, moving
    obstacles at their true future positions, wheel saturation applied)."""
    from .features import cmd_to_wheels
    from .geometry import clearance
    wl, wr = cmd_to_wheels(v, w, cfg)
    r, L = cfg["wheel_radius"], cfg["axle_length"]
    v, w = r * (wl + wr) / 2.0, r * (wr - wl) / L
    x, y, th = pose
    dt = 0.05
    for i in range(int(n_steps / cfg["control_hz"] / dt)):
        x += v * dt * math.cos(th + w * dt / 2)
        y += v * dt * math.sin(th + w * dt / 2)
        th += w * dt
        bx, by = x + cfg["body_offset_x"] * math.cos(th), y + cfg["body_offset_x"] * math.sin(th)
        if clearance(bx, by, layout, dyn_fn(t0 + (i + 1) * dt)) - cfg["robot_radius"] < cfg["collision_clearance"]:
            return True
    return False
