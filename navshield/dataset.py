"""Stage-2 dataset: sliding windows and collision labels (proposal Section 7).

Row i of an episode = (16 lidar sectors seen at step i, command executed at step i).
Window for step t = rows t-T+1 .. t (indices before the episode start repeat row 0), i.e.
the newest row holds the command about to be executed -- the same layout the runtime
WindowBuffer produces for the shield.
Label y_k(t) = 1 if the robot touches an obstacle while executing steps t .. t+k-1.

Windows never cross episode boundaries, and splits are assigned per map id (all
episodes of a map are in one split), so no window, and no part of an overlapping window,
can appear in two splits (TA feedback 1)."""
import glob
import os

import numpy as np
import pandas as pd

from .shield import window_row

LIDAR = [f"lidar_{i:02d}" for i in range(16)]


def load_runs(dirs):
    steps, eps = [], []
    for d in dirs:
        s = pd.read_csv(os.path.join(d, "steps.csv"))
        e = pd.read_csv(os.path.join(d, "episodes.csv"))
        e = e[e.outcome != "sim_error"]
        uid = e.seed.astype(np.int64) * 100000 + e.episode
        e = e.assign(uid=uid.values)
        s = s.merge(e[["episode", "uid", "outcome", "seed"]], on="episode", how="inner")
        steps.append(s)
        eps.append(e)
    return pd.concat(steps, ignore_index=True), pd.concat(eps, ignore_index=True)


def build(steps, cfg, T, horizons):
    """Returns dict with rows (n,18) float32, idx (n,T) int64 window row indices, y (n,len(k)),
    plus per-row metadata."""
    steps = steps.sort_values(["uid", "step"]).reset_index(drop=True)
    sect = steps[LIDAR].to_numpy(np.float32)
    wmax = max(abs(x) for x in cfg["angular_speeds"])
    rows = np.concatenate([sect / cfg["lidar_max_range"], steps[["v_cmd"]].to_numpy(np.float32) / cfg["linear_speed"],
                           steps[["w_cmd"]].to_numpy(np.float32) / wmax], 1).astype(np.float32)
    assert np.allclose(rows[0], window_row(sect[0], steps.v_cmd.iloc[0], steps.w_cmd.iloc[0], cfg))
    uid = steps.uid.to_numpy()
    starts = np.r_[0, np.flatnonzero(np.diff(uid)) + 1]
    ends = np.r_[starts[1:], len(uid)]
    ep_start = np.repeat(starts, ends - starts)
    ep_end = np.repeat(ends, ends - starts)                      # exclusive
    i = np.arange(len(uid))
    idx = np.maximum(i[:, None] - np.arange(T - 1, -1, -1)[None, :], ep_start[:, None])
    coll_ep = np.repeat(steps.groupby("uid", sort=True).collision.max().to_numpy() > 0, ends - starts)
    to_end = ep_end - 1 - i                                       # steps until the last row
    y = np.stack([(coll_ep & (to_end < k)) for k in horizons], 1).astype(np.float32)
    front = steps[[LIDAR[j] for j in cfg["shield"]["front_sectors"]]].to_numpy().min(1)
    return {"rows": rows, "idx": idx, "y": y, "uid": uid, "step": steps.step.to_numpy(),
            "t": steps.t.to_numpy(), "map_id": steps.map_id.to_numpy(), "eps": steps.eps.to_numpy(),
            "min_range": steps.min_range.to_numpy(np.float32), "front_range": front.astype(np.float32),
            "collision": steps.collision.to_numpy(), "injected": steps.injected.to_numpy()}


def split_dirs(root, split):
    return sorted(d for d in glob.glob(os.path.join(root, f"{split}_*")) if os.path.isfile(os.path.join(d, "steps.csv")))


def build_split(root, split, cfg):
    steps, eps = load_runs(split_dirs(root, split))
    d = build(steps, cfg, cfg["window_T"], cfg["horizons_k"])
    lo, hi = cfg["maps"][split]
    assert ((d["map_id"] >= lo) & (d["map_id"] <= hi)).all(), "map leaked into the wrong split"
    return d, eps
