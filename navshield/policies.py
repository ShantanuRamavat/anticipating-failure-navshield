"""Week-1 baseline policies. Both map the 19-dim observation to one of 5 discrete actions,
the same interface the Week-2 DQN will use, so they are drop-in replacements for it."""
import math

import numpy as np

# action indices: 0 hard right, 1 soft right, 2 straight, 3 soft left, 4 hard left
HARD_RIGHT, SOFT_RIGHT, STRAIGHT, SOFT_LEFT, HARD_LEFT = range(5)


class RandomPolicy:
    name = "random"

    def __init__(self, n_actions=5, seed=0):
        self.n = n_actions
        self.rng = np.random.default_rng(seed)

    def reset(self):
        pass

    def act(self, obs):
        return int(self.rng.integers(self.n))


class ReactivePolicy:
    """Hand-crafted goal-seeking controller with lidar obstacle avoidance.

    1. Something within front_stop_dist in the front 3 sectors -> hard turn toward
       the more open half of the scan (decision is latched to stop left/right dithering).
    2. Something within side_avoid_dist on a front-diagonal sector -> soft turn away.
    3. Otherwise steer toward the goal: pick the action whose angular rate best
       matches heading_gain * heading_error."""

    name = "reactive"

    def __init__(self, cfg):
        self.cfg = cfg
        rc = cfg["reactive"]
        self.front = rc["front_stop_dist"] / cfg["lidar_max_range"]
        self.side = rc["side_avoid_dist"] / cfg["lidar_max_range"]
        self.k = rc["heading_gain"]
        self.w = np.array(cfg["angular_speeds"])
        self.latched = None

    def reset(self):
        self.latched = None

    def act(self, obs):
        s = obs[:16]
        heading_err = float(obs[17]) * math.pi
        front = min(s[0], s[1], s[15])
        if front < self.front:
            if self.latched is None:
                left_open = s[1:8].mean()
                right_open = s[9:16].mean()
                self.latched = HARD_LEFT if left_open >= right_open else HARD_RIGHT
            return self.latched
        self.latched = None
        if s[1] < self.side or s[2] < self.side:
            return SOFT_RIGHT
        if s[15] < self.side or s[14] < self.side:
            return SOFT_LEFT
        target_w = self.k * heading_err
        return int(np.argmin(np.abs(self.w - target_w)))


def make_policy(name, cfg, seed=0):
    if name == "random":
        return RandomPolicy(len(cfg["angular_speeds"]), seed)
    if name == "reactive":
        return ReactivePolicy(cfg)
    raise ValueError(name)
