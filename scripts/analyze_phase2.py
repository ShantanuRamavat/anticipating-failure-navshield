"""Phase 2 analysis: Stage-1 training/selection and the Week-5 shield sweep (Q2).

  python scripts/analyze_phase2.py [--sweep clean noisy]
Outputs (results/phase2/):
  fig_dqn_training.png    rolling goal / collision rate of every DQN run vs environment steps
  ckpt_eval.json          validation-map results of the candidate checkpoints + reactive policy
  sweep_<tag>.json        per-configuration closed-loop metrics, mean +- std over 3 seeds
  fig_q2_<tag>.png        collision rate vs travel-time overhead (the proposal's Figure 1b)
"""
import argparse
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
OUT = os.path.join(ROOT, "results", "phase2")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
FAM = {"none": ("B1 no shield", "k", "s"), "dist": ("B2 distance shield (sweep d)", "#2ca02c", "^"),
       "cnn": ("learned shield, 1D-CNN T=10 (sweep tau)", "#1f77b4", "o"),
       "mlp": ("B3 learned shield, T=1 (sweep tau)", "#ff7f0e", "D")}


def rates(e):
    n = len(e)
    g, c = (e.outcome == "goal").sum(), (e.outcome == "collision").sum()
    return {"episodes": int(n), "goal_rate": g / n, "collision_rate": c / n, "timeout_rate": (e.outcome == "timeout").sum() / n,
            "goals_to_collisions": float(g / c) if c else float("inf"),
            "mean_time_to_goal_s": float(e[e.outcome == "goal"].sim_time_s.mean())}


# ---- Stage 1 ----------------------------------------------------------------------------
def dqn_training():
    """Webots runs from scratch (goal / collision rate, Q-mean vs. true return) and the 2D-twin runs
    (validation-map goal / collision rate of each checkpoint, *_abl_s0 and *_long_s0)."""
    runs = sorted(glob.glob(os.path.join(ROOT, "results", "p2", "dqn", "*", "train_episodes.csv")))
    if not runs:
        return
    twin = sorted(glob.glob(os.path.join(ROOT, "results", "p2", "dqn2d", "*_s0", "val_eval.json")))
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.7))
    for f in runs:
        d = pd.read_csv(f)
        name = os.path.basename(os.path.dirname(f))
        w = 300
        l, = ax[0].plot(d.env_steps / 1e3, (d.outcome == "goal").rolling(w, min_periods=50).mean(), lw=1.3,
                        label=f"Webots {name}: goal")
        ax[0].plot(d.env_steps / 1e3, (d.outcome == "collision").rolling(w, min_periods=50).mean(), lw=1.0, ls="--",
                   color=l.get_color(), label=f"Webots {name}: collision")
        q = pd.to_numeric(d.q_mean, errors="coerce")
        ax[1].plot(d.env_steps / 1e3, q.rolling(w, min_periods=50).mean(), color=l.get_color(), lw=1.3,
                   label=f"{name}: mean Q (net)")
        ax[1].plot(d.env_steps / 1e3, (d["return"] * 0.1).rolling(w, min_periods=50).mean(), color=l.get_color(),
                   lw=1.0, ls=":", label=f"{name}: episode return x reward_scale")
    ax[0].set(xlabel="environment steps (thousands)", ylim=(0, 1),
              title="DQN from scratch in Webots (training episodes)")
    ax[1].axhline(0, color="k", lw=0.5)
    ax[1].set(xlabel="environment steps (thousands)", title="Q over-estimation: net Q vs. true return")
    for f in twin:
        v = json.load(open(f))
        name = os.path.basename(os.path.dirname(f)).replace("_s0", "")
        x = [r["env_steps"] / 1e3 for r in v]
        l, = ax[2].plot(x, [r["goal"] for r in v], marker="o", ms=3, lw=1.2, label=name)
        ax[2].plot(x, [r["collision"] for r in v], marker="x", ms=3, lw=0.8, ls="--", color=l.get_color())
    if twin:
        ax[2].set(xlabel="environment steps (thousands)", ylim=(0, 1),
                  title="2D twin (val maps): goal solid, collision dashed")
        ax[2].legend(fontsize=6, frameon=False, ncol=2)
    for a_ in ax[:2]:
        a_.legend(fontsize=6.5, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_dqn_training.png"), dpi=160)
    plt.close(fig)


def ckpt_eval():
    res = {}
    for d in sorted(glob.glob(os.path.join(ROOT, "results", "p2", "ckpt_eval", "*"))):
        f = os.path.join(d, "episodes.csv")
        if os.path.isfile(f):
            e = pd.read_csv(f)
            e = e[e.outcome != "sim_error"]
            if len(e):
                res[os.path.basename(d)] = rates(e)
    if res:
        json.dump(res, open(os.path.join(OUT, "ckpt_eval.json"), "w"), indent=1)
        for k, v in sorted(res.items(), key=lambda kv: -kv[1]["goal_rate"]):
            print(f"{k:28s} goal {v['goal_rate']:.2f} coll {v['collision_rate']:.2f} timeout {v['timeout_rate']:.2f}"
                  f" t {v['mean_time_to_goal_s']:.1f}s (n={v['episodes']})")
    return res


# ---- Stage-2 dataset summary --------------------------------------------------------------------
def dataset(tag="reactive"):
    """Per split: maps, episodes, steps, outcomes (overall and at eps 0), positive windows per k."""
    from navshield import load_config
    cfg = load_config()
    root = os.path.join(ROOT, "results", "p2", "data", tag)
    if not os.path.isdir(root):
        return None
    out = {}
    for split in ("train", "val", "test"):
        fs = glob.glob(os.path.join(root, f"{split}_*", "episodes.csv"))
        if not fs:
            continue
        e = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
        e = e[e.outcome != "sim_error"]
        r = {"maps": cfg["maps"][split], "episodes": int(len(e)), "steps": int(e.steps.sum()),
             **{k: float(v) for k, v in e.outcome.value_counts(normalize=True).items()},
             "eps0": {k: float(v) for k, v in e[e.eps == 0].outcome.value_counts(normalize=True).items()}}
        cache = os.path.join(root, f"cache_{split}.npz")
        if os.path.isfile(cache):
            y = np.load(cache)["y"]
            r["windows"] = int(len(y))
            r["positives"] = {int(k): int(v) for k, v in zip(cfg["horizons_k"], y.sum(0))}
        out[split] = r
    json.dump(out, open(os.path.join(OUT, f"dataset_{tag}.json"), "w"), indent=1)
    return out


# ---- Week 5 sweep -----------------------------------------------------------------------------
def load_sweep(tag):
    rows = []
    for f in glob.glob(os.path.join(ROOT, "results", "p2", "sweep", tag, "*", "s*", "episodes.csv")):
        e = pd.read_csv(f)
        e["config"] = os.path.basename(os.path.dirname(os.path.dirname(f)))
        rows.append(e)
    e = pd.concat(rows, ignore_index=True)
    return e[e.outcome != "sim_error"]


def config_metrics(e, base):
    """Per seed, then mean/std. Travel-time overhead uses matched episodes: same (seed, episode)
    reached the goal both with this configuration and without a shield."""
    per = []
    for seed, es in e.groupby("seed"):
        r = rates(es)
        b = base[base.seed == seed].set_index("episode")
        s = es.set_index("episode")
        both = s.index[(s.outcome == "goal") & b.reindex(s.index).outcome.eq("goal")]
        r["overhead"] = float(s.loc[both, "sim_time_s"].sum() / b.loc[both, "sim_time_s"].sum() - 1.0) if len(both) else np.nan
        r["matched_successes"] = int(len(both))
        r["interventions_per_episode"] = float(es.interventions.mean())
        r["fp_fraction"] = float(es.fp_interventions.sum() / es.interventions.sum()) if es.interventions.sum() else np.nan
        r["shield_time_fraction"] = float(es.shield_steps.sum() / es.steps.sum())
        col = es[es.outcome == "collision"]
        warned = pd.to_numeric(col.warned, errors="coerce")
        lead = pd.to_numeric(col.lead_time_s, errors="coerce")
        r["residual_collisions_warned"] = float(warned.mean()) if warned.notna().any() else np.nan
        r["residual_lead_median_s"] = float(lead[warned == 1].median()) if (warned == 1).any() else np.nan
        per.append(r)
    keys = per[0].keys()
    out = {}
    for k in keys:
        v = np.array([p[k] for p in per], float)
        out[k] = float(np.nanmean(v)) if np.isfinite(v).any() else None
        out[k + "_std"] = float(np.nanstd(v)) if np.isfinite(v).any() else None
    out["n_seeds"] = len(per)
    # pooled over seeds
    pooled = rates(e)
    out["pooled_collision_rate"] = pooled["collision_rate"]
    out["pooled_goal_rate"] = pooled["goal_rate"]
    out["pooled_goals_to_collisions"] = pooled["goals_to_collisions"]
    return out


def sweep(tag):
    e = load_sweep(tag)
    base = e[e.config == "none"]
    res = {c: config_metrics(ec, base) for c, ec in e.groupby("config")}
    # dominance: for every distance-shield point, the cheapest learned point that is at least as safe
    dom = {}
    for fam in ("cnn", "mlp"):
        L = {c: v for c, v in res.items() if c.startswith(fam + "_")}
        if not L:
            continue
        for c, v in res.items():
            if not c.startswith("dist_"):
                continue
            ok = [(lv["overhead"], lc) for lc, lv in L.items() if lv["collision_rate"] <= v["collision_rate"] + 1e-9
                  and lv["overhead"] is not None]
            dom.setdefault(fam, {})[c] = {"dist_collision": v["collision_rate"], "dist_overhead": v["overhead"],
                                          "best_learned": min(ok)[1] if ok else None,
                                          "learned_overhead": min(ok)[0] if ok else None}
    # per-episode transitions vs. no shield (same seed, episode): prevented and newly created collisions
    b = base.set_index(["seed", "episode"]).outcome
    trans = {}
    for c, ec in e.groupby("config"):
        x = ec.set_index(["seed", "episode"]).outcome.reindex(b.index)
        trans[c] = {"prevented": int(((b == "collision") & (x != "collision")).sum()),
                    "prevented_to_goal": int(((b == "collision") & (x == "goal")).sum()),
                    "prevented_to_timeout": int(((b == "collision") & (x == "timeout")).sum()),
                    "new_collisions": int(((b != "collision") & (x == "collision")).sum()),
                    "collisions": int((x == "collision").sum()), "baseline_collisions": int((b == "collision").sum())}
    json.dump({"configs": res, "dominance": dom, "transitions": trans}, open(os.path.join(OUT, f"sweep_{tag}.json"), "w"),
              indent=1)

    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for fam, (lab, colr, mk) in FAM.items():
        cs = sorted([c for c in res if c.split("_")[0] == fam or c == fam], key=lambda c: float(c.split("_")[1]) if "_" in c else 0)
        if not cs:
            continue
        x = np.array([res[c]["collision_rate"] for c in cs]) * 100
        xe = np.array([res[c]["collision_rate_std"] for c in cs]) * 100
        for ax, key in zip(axs, ("overhead", "goal_rate")):
            y = np.array([res[c][key] if res[c][key] is not None else np.nan for c in cs]) * 100
            ye = np.array([res[c][key + "_std"] or 0 for c in cs]) * 100
            ax.errorbar(x, y, xerr=xe, yerr=ye, color=colr, marker=mk, ms=6, lw=1.5 if fam != "none" else 0,
                        elinewidth=0.6, capsize=2, label=lab, ls="--" if fam == "dist" else "-")
            for c, xi, yi in zip(cs, x, y):
                if fam != "none":
                    ax.annotate(c.split("_")[1], (xi, yi), textcoords="offset points", xytext=(4, 3), fontsize=7, color=colr)
    axs[0].set(xlabel="collision rate (%)", ylabel="travel-time overhead vs. no shield (%)",
               title=f"Q2: collisions vs. time overhead (test maps, {tag})")
    axs[1].set(xlabel="collision rate (%)", ylabel="goal rate (%)", title="Q2: collisions vs. goals (timeouts are the cost)")
    axs[0].legend(fontsize=8, frameon=False)
    for ax in axs:
        ax.set_xlim(left=0)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"fig_q2_{tag}.png"), dpi=160)
    plt.close(fig)
    for c in sorted(res, key=lambda c: (c.split("_")[0], c)):
        v = res[c]
        print(f"{c:10s} coll {v['collision_rate']:.3f}±{v['collision_rate_std']:.3f} goal {v['goal_rate']:.3f} "
              f"timeout {v['timeout_rate']:.3f} overhead {100 * (v['overhead'] or 0):5.1f}% "
              f"int/ep {v['interventions_per_episode']:.2f} fp {v['fp_fraction'] if v['fp_fraction'] is not None else float('nan'):.2f}")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", nargs="*", default=[])
    a = ap.parse_args()
    dqn_training()
    ckpt_eval()
    dataset()
    for t in a.sweep:
        sweep(t)
