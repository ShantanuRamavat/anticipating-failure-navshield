"""Unit tests for the Phase 2 definitions.  Run: python -m pytest tests -q"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from navshield import load_config  # noqa: E402
from navshield.dataset import LIDAR, build  # noqa: E402
from navshield.maps import get_layout, split_maps  # noqa: E402
from navshield.metrics import warning_onset  # noqa: E402
from navshield.shield import (DistanceDetector, Shield, WindowBuffer, recovery_turn,  # noqa: E402
                              window_row)

cfg = load_config()


def _episode(n, collide, uid=0, seed=1):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.uniform(0.2, 3.5, (n, 16)), columns=LIDAR)
    df["v_cmd"] = rng.choice([0.0, 0.15], n)
    df["w_cmd"] = rng.choice([-1.5, 0.0, 0.75], n)
    df["uid"], df["step"], df["t"] = uid, np.arange(n), (np.arange(n) + 1) * 0.1
    df["collision"] = 0
    if collide:
        df.loc[n - 1, "collision"] = 1
    for c in ("map_id", "eps", "min_range", "injected"):
        df[c] = 0
    return df


def test_runtime_window_equals_offline_window():
    ep = _episode(15, False)
    d = build(ep, cfg, 10, [2])
    buf = WindowBuffer(10)
    for t in range(15):
        r = ep.iloc[t]
        cur = window_row(r[LIDAR].to_numpy(float), r.v_cmd, r.w_cmd, cfg)
        np.testing.assert_allclose(buf.window(cur), d["rows"][d["idx"][t]], rtol=1e-6)
        buf.push(cur)


def test_labels_mark_last_k_steps_of_collision_episodes_only():
    steps = pd.concat([_episode(30, True, uid=1), _episode(25, False, uid=2)], ignore_index=True)
    d = build(steps, cfg, 10, [2, 5, 10, 20])
    y = d["y"][d["uid"] == 1]
    assert y[:, 0].sum() == 2 and y[-2:, 0].all() and y[:, 3].sum() == 20
    assert d["y"][d["uid"] == 2].sum() == 0
    assert (d["idx"][d["uid"] == 2] >= np.flatnonzero(d["uid"] == 2)[0]).all()   # no cross-episode windows


def test_shield_hold_and_release_are_detector_independent():
    sh = Shield(DistanceDetector(0.3, cfg["shield"]["front_sectors"]), cfg)
    close = np.full(16, 3.0)
    close[1] = 0.2                        # obstacle front-left
    far = np.full(16, 3.0)
    v, w, info = sh.filter(None, close, 0.15, 0.0)
    assert info["onset"] and v == 0.0 and w < 0          # stop and turn right, away from it
    # trigger clears at once, but the override holds for min_hold steps and clear_steps clear readings
    n_active = 0
    for _ in range(10):
        v, w, info = sh.filter(None, far, 0.15, 0.0)
        n_active += info["active"]
    sc = cfg["shield"]
    assert n_active == max(sc["min_hold_steps"], sc["clear_steps"]) - 1
    assert (v, w) == (0.15, 0.0)


def test_recovery_turns_away_from_closest_return():
    s = np.full(16, 3.0)
    s[13] = 0.2                           # right side
    assert recovery_turn(s) == +1


def test_warning_onset_bridges_short_gaps():
    a = np.array([0, 1, 0, 0, 0, 1, 1, 0, 1, 1], bool)
    assert warning_onset(a, 9) == 5
    assert warning_onset(np.zeros(10, bool), 9) is None


def test_map_splits_are_disjoint_and_maps_differ():
    tr, va, te = (set(split_maps(cfg, s)) for s in ("train", "val", "test"))
    assert not (tr & va or tr & te or va & te)
    a, b = get_layout(min(te)), get_layout(min(tr))
    assert any(abs(x["x"] - y["x"]) > 1e-6 for x, y in zip(a["cylinders"], b["cylinders"]))


def test_fast_2d_twin_matches_shared_geometry():
    """The vectorised 2D twin used for DQN pre-training ray-casts and referees exactly like
    navshield.geometry (the code the Webots supervisor uses for clearance)."""
    import math
    import random
    from navshield.geometry import clearance, dynamic_position, raycast
    from navshield.sim2d_fast import FastSim2D
    env = FastSim2D(cfg, get_layout, split_maps(cfg, "test"), seed=3)
    rng = random.Random(0)
    for ep in range(4):
        env.reset(ep)
        lay = env.m["lay"]
        dyn = [dynamic_position(d, env.dyn_t) for d in lay["dynamic"]]
        x, y, th = rng.uniform(-3.5, 3.5), rng.uniform(-3.5, 3.5), rng.uniform(-3, 3)
        ref = np.array([raycast(x, y, th + a, lay, dyn, 3.5) for a in env.angles])
        assert np.allclose(env._raycast(x, y, th), ref, atol=1e-9)
        env.pose = [x - cfg["body_offset_x"] * math.cos(th), y - cfg["body_offset_x"] * math.sin(th), th]
        assert abs(env._clearance() - (clearance(x, y, lay, dyn) - cfg["robot_radius"])) < 1e-9


def test_windows_never_cross_episodes_and_episodes_stay_in_one_split():
    """TA comment 2: keep entire episodes together. Every window is built from rows of a single
    episode, and the split is a function of the map id, so all rows of an episode (and every
    overlapping window) land in the same split; the Phase 1 map 0 used for the corridor case study
    is in no split at all."""
    eps = [_episode(n, c, uid=u, seed=u + 3) for u, (n, c) in enumerate([(7, True), (25, False), (12, True)])]
    for u, e in enumerate(eps):
        e["map_id"] = [5, 45, 60][u]
    d = build(pd.concat(eps, ignore_index=True), cfg, 10, [5])
    assert (d["uid"][d["idx"]] == d["uid"][:, None]).all()
    ranges = {s: cfg["maps"][s] for s in ("train", "val", "test")}

    def split_of(m):
        return [s for s, (lo, hi) in ranges.items() if lo <= m <= hi]
    for u in np.unique(d["uid"]):
        assert len({tuple(split_of(m)) for m in d["map_id"][d["uid"] == u]}) == 1
    assert split_of(0) == []


def test_min_risk_recovery_picks_lowest_risk_candidate_for_any_detector():
    from navshield.shield import MinRiskRecovery
    # fake predictor: risk = forward speed of the newest row (so a rotation in place is safest)
    def scorer(win):
        return float(win[-1, 16]) + 0.01 * float(win[-1, 17])
    rec = MinRiskRecovery(scorer, cfg)
    sh = Shield(DistanceDetector(0.3, cfg["shield"]["front_sectors"]), cfg, rec)
    close = np.full(16, 3.0)
    close[0] = 0.2
    win = np.stack([window_row(close, 0.15, 0.0, cfg)] * 10)
    v, w, info = sh.filter(win, close, 0.15, 0.0)
    assert info["onset"] and v == 0.0 and w < 0      # lowest fake risk: rotate right in place
