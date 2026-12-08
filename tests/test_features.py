"""Unit tests for the Phase 1 definitions.  Run: python -m pytest tests -q"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from navshield import load_config  # noqa: E402
from navshield.features import build_observation, cmd_to_wheels, reward, scan_angles, sectorize  # noqa: E402

cfg = load_config()


def test_sector_zero_is_forward():
    ang = scan_angles(360)
    ranges = np.full(360, 3.5)
    ranges[180] = 0.5  # Webots index 180 = straight ahead
    ranges[90] = 0.7   # index 90 = +90 deg = left
    s = sectorize(ranges, ang, 16)
    assert s[0] == 0.5 and s[4] == 0.7 and np.argmin(s) == 0


def test_observation_is_19_dim_and_bounded():
    obs = build_observation(np.full(16, 1.0), (0.0, 0.0, 0.0), (1.0, 1.0), 4, cfg)
    assert obs.shape == (19,)
    assert np.all(obs[:16] <= 1) and -1 <= obs[17] <= 1 and obs[18] == 1.0


def test_wheel_saturation_keeps_curvature():
    wl, wr = cmd_to_wheels(0.15, 1.5, cfg)
    assert max(abs(wl), abs(wr)) <= cfg["max_wheel_speed"] + 1e-9
    r, L = cfg["wheel_radius"], cfg["axle_length"]
    v, w = r * (wl + wr) / 2, r * (wr - wl) / L
    assert math.isclose(v / w, 0.15 / 1.5, rel_tol=1e-9)


def test_reward_matches_proposal():
    # 0.1 m progress, nothing near: 2.5 * 0.1 - 0.01
    assert math.isclose(reward(2.0, 1.9, 1.0, False, False, cfg), 0.24)
    # 0.15 m from an obstacle adds -0.5 * 0.10; a collision adds -100
    assert math.isclose(reward(2.0, 2.0, 0.15, False, True, cfg), -0.01 - 0.05 - 100)
