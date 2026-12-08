"""Phase 1 analysis: aggregate the Webots baseline runs, check log integrity, and write
figures + summary JSON.

Outputs (results/phase1/):
  summary.json             per-policy metrics, log integrity, sensor check numbers
  fig_trajectories.png     sample episodes of both policies on the arena map
  fig_lidar_check.png      measured LDS-01 scan vs exact ray cast
"""
import glob
import json
import os
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from navshield import load_config, load_layout  # noqa: E402
from plot_arena import draw_arena  # noqa: E402

OUT = os.path.join(ROOT, "results", "phase1")
os.makedirs(OUT, exist_ok=True)
cfg, lay = load_config(), load_layout()
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def load_runs(policy):
    eps, steps = [], []
    for d in sorted(glob.glob(os.path.join(ROOT, "results", "webots", f"{policy}_s*"))):
        if d.endswith("_video"):
            continue
        e = pd.read_csv(os.path.join(d, "episodes.csv"))
        s = pd.read_csv(os.path.join(d, "steps.csv"))
        seed = int(e["seed"].iloc[0])
        e["uid"] = seed * 1000 + e["episode"]
        s["episode"] = seed * 1000 + s["episode"]
        eps.append(e)
        steps.append(s)
    return pd.concat(eps, ignore_index=True), pd.concat(steps, ignore_index=True)


summary = {"policies": {}}
data = {}
for pol in ("random", "reactive"):
    e_all, s = load_runs(pol)
    data[pol] = (e_all, s)
    e = e_all[e_all.outcome != "sim_error"]  # rates over episodes the simulator completed cleanly
    n = len(e)
    goals = int((e.outcome == "goal").sum())
    cols = int((e.outcome == "collision").sum())
    succ = e[e.outcome == "goal"]
    summary["policies"][pol] = {
        "episodes": n, "seeds": sorted(e.seed.unique().tolist()), "control_steps": int(len(s)),
        "sim_hours": round(e.sim_time_s.sum() / 3600, 2),
        "goal_rate": goals / n, "collision_rate": cols / n, "timeout_rate": 1 - (goals + cols) / n,
        "goals_to_collisions": (goals / cols) if cols else None,
        "mean_steps": float(e.steps.mean()),
        "mean_time_to_goal_s": float(succ.sim_time_s.mean()) if len(succ) else None,
        "path_efficiency_on_success": float((succ.start_goal_dist_m / succ.path_length_m).mean()) if len(succ) else None,
        "mean_return": float(e["return"].mean()),
        "odom_drift_median_m": float(e.odom_drift_m.median()), "odom_drift_p95_m": float(e.odom_drift_m.quantile(.95)),
        "per_seed_goal_rate": {int(k): float((g.outcome == "goal").mean()) for k, g in e.groupby("seed")},
        "per_seed_collision_rate": {int(k): float((g.outcome == "collision").mean()) for k, g in e.groupby("seed")},
    }

# ---- log integrity: every logged value finite, every episode terminated exactly once ----
for pol, (e, s) in data.items():
    num = s.select_dtypes("number")
    summary["policies"][pol]["log_rows_all_finite"] = bool(np.isfinite(num.to_numpy()).all())
    summary["policies"][pol]["sim_errors"] = int((e.outcome == "sim_error").sum())
    summary["policies"][pol]["done_flags_match_episodes"] = bool(s.groupby("episode").done.sum().eq(1).all())

# ---- sensor check numbers ----
sc_dir = os.path.join(ROOT, "results", "webots", "sensor_check")
sc = json.load(open(os.path.join(sc_dir, "sensor_check.json")))
summary["sensor_check"] = sc

# ---- environment check ----
envf = os.path.join(ROOT, "results", "env_check.json")
if os.path.isfile(envf):
    summary["environment"] = json.load(open(envf))

with open(os.path.join(OUT, "summary.json"), "w") as f:
    json.dump(summary, f, indent=2, default=float)

# ---- figures ----
# 1) trajectories: 6 paired episodes (same start/goal for both policies), seed 0
fig, axes = plt.subplots(1, 2, figsize=(11, 5.4))
colors = {"goal": "#2a9d4b", "collision": "#d1495b", "timeout": "#8d8d8d"}
for ax, pol in zip(axes, ("random", "reactive")):
    draw_arena(ax, lay)
    e, s = data[pol]
    for uid in range(0, 8):
        g = s[s.episode == uid]
        if g.empty:
            continue
        oc = e[e.uid == uid].outcome.iloc[0]
        ax.plot(g.gt_x, g.gt_y, color=colors[oc], lw=1.3, alpha=.9)
        ax.plot(g.gt_x.iloc[0], g.gt_y.iloc[0], "o", ms=4, color="k")
        ax.plot(g.goal_x.iloc[0], g.goal_y.iloc[0], "*", ms=11, color=colors[oc], mec="k", mew=.5)
        if oc == "collision":
            ax.plot(g.gt_x.iloc[-1], g.gt_y.iloc[-1], "x", ms=8, mew=2, color=colors[oc])
    r = summary["policies"][pol]
    ax.set_title(f"{pol} policy - goal {r['goal_rate']:.1%}, collision {r['collision_rate']:.1%} "
                 f"(n={r['episodes']})", fontsize=10)
    ax.set_xlabel("x (m)")
axes[0].set_ylabel("y (m)")
handles = [plt.Line2D([], [], color=c, lw=2, label=k) for k, c in colors.items()]
handles += [plt.Line2D([], [], color="k", marker="o", ls="", ms=4, label="start"),
            plt.Line2D([], [], color="#888", marker="*", ls="", ms=10, label="goal")]
fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False)
fig.suptitle("Same 8 start/goal pairs (seed 0) driven by each Week-1 policy in Webots", fontsize=11)
fig.tight_layout(rect=(0, 0.06, 1, 0.96))
fig.savefig(os.path.join(OUT, "fig_trajectories.png"), dpi=150)
plt.close(fig)

# 2) lidar check: polar plot of measured vs ray-cast at pose 0
sc_scan = pd.read_csv(os.path.join(sc_dir, "scans.csv"))
p0 = sc_scan[sc_scan.pose == 0]
fig = plt.figure(figsize=(10.5, 4.6))
ax1 = fig.add_subplot(1, 2, 1, projection="polar")
ax1.plot(p0.bearing_rad, p0.expected_m, color="#4d73b3", lw=2.2, label="exact ray cast of arena")
ax1.plot(p0.bearing_rad, p0.measured_m, ".", ms=2.5, color="#d1495b", label="LDS-01 in Webots")
ax1.set_theta_zero_location("N")
ax1.set_rmax(3.5)
ax1.set_title("Pose 0 scan (0 deg = robot forward)", fontsize=10)
ax1.legend(loc="lower center", bbox_to_anchor=(0.5, -0.22), fontsize=8, frameon=False)
ax2 = fig.add_subplot(1, 2, 2)
valid = (sc_scan.measured_m < 3.49) & (sc_scan.expected_m < 3.49)
err = (sc_scan.measured_m - sc_scan.expected_m)[valid] * 100
ax2.hist(err.clip(-15, 15), bins=60, color="#4d73b3")
ax2.axvline(0, color="k", lw=.8)
ax2.set_xlabel("measured - expected range (cm), 6 poses, clipped at +/-15")
ax2.set_ylabel("rays")
ax2.set_title(f"Median |error| {np.median(np.abs(err)):.1f} cm over {valid.sum()} rays", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_lidar_check.png"), dpi=150)
plt.close(fig)

print(json.dumps({k: v for k, v in summary.items() if k != "sensor_check"}, indent=2, default=float))
