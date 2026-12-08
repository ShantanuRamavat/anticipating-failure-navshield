"""Week 4 offline analysis on the held-out TEST maps.

  python scripts/eval_predictor.py --tag dqn
Outputs (results/p2/offline/<tag>/):
  metrics.json            AP / ROC-AUC / P / R / F1 per (detector, k), mean +- std over seeds
  lead_time.json          warning lead time per detector at a matched false-alarm budget (TA feedback 2)
  fig_q1_horizon.png      AP vs horizon (Q1) incl. T = 1 ablation and distance baselines
  fig_pr.png              precision-recall curves at each horizon
  fig_calibration.png     reliability diagram of the CNN
  fig_lead_time.png       lead-time distributions
Thresholds (best-F1, false-alarm budget) are always chosen on the VALIDATION maps.
"""
import argparse
import json
import os
import sys

import matplotlib
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from navshield import load_config  # noqa: E402
from navshield.metrics import lead_time_s  # noqa: E402
from train_predictor import get_split, load_scores  # noqa: E402

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
COL = {"cnn": "#1f77b4", "lstm": "#9467bd", "mlp": "#ff7f0e", "dist_front": "#2ca02c", "dist_omni": "#8c8c8c"}
LABEL = {"cnn": "1D-CNN (T=10)", "lstm": "LSTM (T=10)", "mlp": "MLP, T=1 ablation (B3)",
         "dist_front": "min front range (B2 signal)", "dist_omni": "min range, all sectors"}
FAR_BUDGET = 0.05   # alarms on 5 % of safe steps


def prf_at(y, p, thr):
    a = p >= thr
    tp, fp, fn = (a & (y == 1)).sum(), (a & (y == 0)).sum(), (~a & (y == 1)).sum()
    P = tp / max(tp + fp, 1)
    R = tp / max(tp + fn, 1)
    return float(P), float(R), float(2 * P * R / max(P + R, 1e-9))


def best_f1_thr(y, p):
    P, R, th = precision_recall_curve(y, p)
    f = 2 * P * R / np.maximum(P + R, 1e-9)
    return float(th[np.argmax(f[:-1])])


def far_thr(p, safe, budget):
    """Threshold giving an alarm on `budget` of safe steps."""
    return float(np.quantile(p[safe], 1.0 - budget))


def episode_lead_times(d, alarm):
    """Per test collision episode: lead time from the first warning of the final alarm run."""
    out, missed = [], 0
    uid = d["uid"]
    starts = np.r_[0, np.flatnonzero(np.diff(uid)) + 1]
    ends = np.r_[starts[1:], len(uid)]
    for s, e in zip(starts, ends):
        if d["collision"][e - 1] != 1:
            continue
        T = e - 1 - s
        lt, warned = lead_time_s(alarm[s:e], T, float(d["t"][e - 1]))
        out.append(lt)
        missed += int(not warned)
    return np.array(out), missed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    cfg = load_config()
    ks = cfg["horizons_k"]
    pdir = os.path.join(ROOT, "results", "p2", "predictor", a.tag)
    out = os.path.join(ROOT, "results", "p2", "offline", a.tag)
    os.makedirs(out, exist_ok=True)
    data = {s: get_split(a.tag, s, cfg) for s in ("val", "test")}
    sc = {s: load_scores(pdir, s) for s in ("val", "test")}
    for s in ("val", "test"):   # distance baselines: closer = riskier
        sc[s]["dist_front"] = -data[s]["front_range"]
        sc[s]["dist_omni"] = -data[s]["min_range"]

    def runs(det, k):
        if det.startswith("dist"):
            return [det]
        return sorted(n for n in sc["test"] if n.startswith(f"{det}_k{k}_"))

    dets = [d for d in ("cnn", "lstm", "mlp") if any(n.startswith(d + "_") for n in sc["test"])] + ["dist_front", "dist_omni"]
    metrics = {"n_test_windows": int(len(data["test"]["y"])),
               "n_test_episodes": int(len(np.unique(data["test"]["uid"]))),
               "n_test_collisions": int(data["test"]["collision"].sum()),
               "test_maps": sorted(np.unique(data["test"]["map_id"]).tolist()),
               "base_rate": {}, "detectors": {}}
    for ki, k in enumerate(ks):
        yt, yv = data["test"]["y"][:, ki], data["val"]["y"][:, ki]
        metrics["base_rate"][k] = float(yt.mean())
        for det in dets:
            vals = []
            for n in runs(det, k):
                pt, pv = sc["test"][n], sc["val"][n]
                thr = best_f1_thr(yv, pv)
                P, R, F = prf_at(yt, pt, thr)
                P5, R5, F5 = prf_at(yt, pt, 0.5) if not det.startswith("dist") else (np.nan,) * 3
                vals.append([average_precision_score(yt, pt), roc_auc_score(yt, pt), P, R, F, P5, R5, F5])
            v = np.array(vals)
            names = ["ap", "auc", "precision", "recall", "f1", "precision@0.5", "recall@0.5", "f1@0.5"]
            metrics["detectors"].setdefault(det, {})[k] = {
                **{m: float(np.mean(v[:, j])) for j, m in enumerate(names)},
                **{m + "_std": float(np.std(v[:, j])) for j, m in enumerate(names)}, "n_seeds": len(v)}

    # ---- Q1 figure: AP vs horizon --------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    hs = np.array(ks) / cfg["control_hz"]
    for det in dets:
        m = [metrics["detectors"][det][k]["ap"] for k in ks]
        s = [metrics["detectors"][det][k]["ap_std"] for k in ks]
        ls = "--" if det.startswith("dist") else "-"
        ax[0].errorbar(hs, m, yerr=s, marker="o", ls=ls, color=COL[det], label=LABEL[det], capsize=3)
        ax[1].plot(hs, [metrics["detectors"][det][k]["auc"] for k in ks], marker="o", ls=ls, color=COL[det])
    ax[0].plot(hs, [metrics["base_rate"][k] for k in ks], ":", color="k", label="chance (positive rate)")
    ax[0].set(xlabel="prediction horizon k (s)", ylabel="average precision (test maps)", xscale="log", xticks=hs,
              xticklabels=[f"{h:g}" for h in hs], ylim=(0, 1))
    ax[1].set(xlabel="prediction horizon k (s)", ylabel="ROC-AUC (test maps)", xscale="log", xticks=hs,
              xticklabels=[f"{h:g}" for h in hs], ylim=(0.5, 1))
    ax[0].legend(fontsize=8, frameon=False)
    ax[0].set_title("Q1: how early is a collision visible?", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_q1_horizon.png"), dpi=160)
    plt.close(fig)

    # ---- PR curves -------------------------------------------------------------------------
    fig, axs = plt.subplots(1, len(ks), figsize=(3.2 * len(ks), 3.2), sharey=True)
    for ki, k in enumerate(ks):
        yt = data["test"]["y"][:, ki]
        for det in dets:
            n = runs(det, k)[0]
            P, R, _ = precision_recall_curve(yt, sc["test"][n])
            axs[ki].plot(R, P, color=COL[det], ls="--" if det.startswith("dist") else "-", lw=1.4, label=LABEL[det])
        axs[ki].set(title=f"k = {k} ({k / cfg['control_hz']:g} s)", xlabel="recall", xlim=(0, 1), ylim=(0, 1))
    axs[0].set_ylabel("precision")
    axs[-1].legend(fontsize=7, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_pr.png"), dpi=160)
    plt.close(fig)

    # ---- calibration (CNN) ------------------------------------------------------------------
    if "cnn" in dets:
        fig, ax = plt.subplots(figsize=(4, 3.8))
        bins = np.linspace(0, 1, 11)
        for ki, k in enumerate(ks):
            p, y = sc["test"][runs("cnn", k)[0]], data["test"]["y"][:, ki]
            b = np.clip(np.digitize(p, bins) - 1, 0, 9)
            xs = [p[b == i].mean() for i in range(10) if (b == i).sum() > 20]
            ys = [y[b == i].mean() for i in range(10) if (b == i).sum() > 20]
            ax.plot(xs, ys, marker="o", label=f"k={k}")
        ax.plot([0, 1], [0, 1], ":", color="k")
        ax.set(xlabel="predicted p", ylabel="observed collision frequency", title="CNN calibration (test maps)")
        ax.legend(fontsize=8, frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "fig_calibration.png"), dpi=160)
        plt.close(fig)

    # ---- warning lead time at a matched false-alarm budget (TA feedback 2) -----------------
    safe_v = data["val"]["y"][:, ks.index(max(ks))] == 0
    lead = {"far_budget": FAR_BUDGET, "definition": "contact time minus decision time of the first step of the "
            "uninterrupted alarm run that ends at the collision (gaps <= 2 steps bridged); thresholds set on "
            "validation maps so each detector alarms on the same fraction of safe steps",
            "detectors": {}}
    rows = []
    for det in dets:
        for k in (ks if not det.startswith("dist") else [None]):
            for n in (runs(det, k)[:1] if k else [det]):
                thr = far_thr(sc["val"][n], safe_v, FAR_BUDGET)
                lt, missed = episode_lead_times(data["test"], sc["test"][n] >= thr)
                key = f"{det}_k{k}" if k else det
                warned = lt[lt > 0]
                lead["detectors"][key] = {
                    "threshold": thr, "n_collisions": int(len(lt)), "missed": int(missed),
                    "miss_rate": float(missed / max(len(lt), 1)),
                    "median_lead_s": float(np.median(warned)) if len(warned) else 0.0,
                    "p25_lead_s": float(np.percentile(warned, 25)) if len(warned) else 0.0,
                    "p75_lead_s": float(np.percentile(warned, 75)) if len(warned) else 0.0,
                    "frac_lead_ge_0.5s": float((lt >= 0.5).mean()), "frac_lead_ge_1s": float((lt >= 1.0).mean()),
                    "horizon_s": (k / cfg["control_hz"]) if k else None}
                rows.append((key, det, lt))
    json.dump(lead, open(os.path.join(out, "lead_time.json"), "w"), indent=1)
    json.dump(metrics, open(os.path.join(out, "metrics.json"), "w"), indent=1)

    fig, ax = plt.subplots(figsize=(8, 3.6))
    keys = [r[0] for r in rows]
    ax.boxplot([r[2] for r in rows], vert=True, showfliers=False, widths=0.6,
               medianprops={"color": "k"}, patch_artist=True,
               boxprops={"facecolor": "#dde6f0"})
    for i, (key, det, lt) in enumerate(rows):
        jit = np.random.default_rng(0).uniform(-0.18, 0.18, len(lt))
        ax.scatter(np.full(len(lt), i + 1) + jit, lt, s=5, color=COL[det], alpha=0.5)
        hz = lead["detectors"][key]["horizon_s"]
        if hz:
            ax.plot([i + 0.7, i + 1.3], [hz, hz], color="r", lw=1)
    ax.set_xticks(range(1, len(keys) + 1))
    ax.set_xticklabels([k.replace("dist_", "dist ").replace("_k", "\nk=") for k in keys], fontsize=7)
    ax.set_ylabel("first warning -> contact (s)")
    ax.set_title(f"Warning lead time on test-map collisions, all detectors at {FAR_BUDGET:.0%} false-alarm "
                 "rate (red bar = horizon k)", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_lead_time.png"), dpi=160)
    plt.close(fig)
    for k in ks:
        print(f"k={k:2d}: " + "  ".join(f"{d} AP {metrics['detectors'][d][k]['ap']:.3f}" for d in dets))
    for key, v in lead["detectors"].items():
        print(f"lead {key:14s} median {v['median_lead_s']:.2f}s  miss {v['miss_rate']:.0%}  >=1s {v['frac_lead_ge_1s']:.0%}")


if __name__ == "__main__":
    main()
