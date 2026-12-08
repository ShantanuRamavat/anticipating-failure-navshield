"""TA comment 2 (Phase 2): corridor-crossing case study.

"Start with the eight collisions at the corridor crossing and measure how long before impact each
shield would have warned the robot. Give both shields the same recovery action, and include safe
crossings to check how often each one intervenes unnecessarily. Keep entire episodes together when
splitting training and test data."

In Phase 1 the reactive policy collided 10 times in 300 episodes on the fixed arena (map 0); 8 of
those were with the moving cylinder that crosses the north corridor. This script

  offline   replays the logged Phase 1 trajectories (lidar, commands, ground-truth pose) through
            every detector -- learned 1D-CNN, T = 1 ablation, front-distance threshold -- and reports
              * per corridor collision: lead time = contact - first warning (navshield.metrics),
              * per *safe* crossing of the same corridor: does the detector alarm (= would the shield
                intervene) during the approach, and is that alarm unnecessary according to the
                geometric oracle (navshield.shield.would_collide, the same oracle the controller uses)?
            Map 0 belongs to no Phase 2 split and the Phase 1 episodes were never used for training,
            so every evaluated episode is unseen as a whole (whole episodes, whole map held out).
            Writes results/p2/corridor/{events.csv, offline.json, fig_corridor_offline.png,
            replay_episodes.json}.
  replay    launches the closed-loop replay: the same Phase 1 episodes (same start, goal and
            moving-cylinder timing; Phase 2 controller SPLIT=phase1) with no shield (CNN monitor),
            the distance shield and the learned shields -- all through the one Shield class, so both
            shields use the same recovery action, durations and release logic.
  closed    analyses the replay -> results/p2/corridor/{closed.json, fig_corridor_closed.png}.

  python scripts/corridor_case_study.py offline --model-cnn <pt> --model-mlp <pt>
  python scripts/corridor_case_study.py replay  --model-cnn <pt> --model-mlp <pt> --taus 0.5 --dists 0.3 --jobs 2
  python scripts/corridor_case_study.py closed
"""
import argparse
import glob
import json
import math
import os
import sys

import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from navshield import load_config  # noqa: E402
from navshield.dataset import LIDAR, build, load_runs  # noqa: E402
from navshield.geometry import _dist_to_box, _dist_to_cyl, _dist_to_segment, dynamic_position  # noqa: E402
from navshield.maps import get_layout  # noqa: E402
from navshield.metrics import lead_time_s, warning_onset  # noqa: E402
from navshield.predictor import load_model  # noqa: E402
from navshield.shield import would_collide  # noqa: E402

OUT = os.path.join(ROOT, "results", "p2", "corridor")
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
COL = {"cnn": "#1f77b4", "mlp": "#ff7f0e", "dist": "#2ca02c"}
LABEL = {"cnn": "learned 1D-CNN (T=10)", "mlp": "learned T=1 ablation (B3)", "dist": "distance threshold (B2)"}


# ---- data ------------------------------------------------------------------------------------
def load_phase1(cfg):
    dirs = [os.path.join(ROOT, d) for d in cfg["corridor_case"]["phase1_runs"]]
    steps, eps = load_runs(dirs)
    steps = steps.assign(map_id=0, eps=0.0, injected=0)
    steps = steps.sort_values(["uid", "step"], kind="stable").reset_index(drop=True)
    return steps, eps


def score_model(path, d):
    model, ck = load_model(path)
    T = ck["T"]
    rows = torch.from_numpy(d["rows"])
    idx = torch.from_numpy(d["idx"][:, -T:])
    out = []
    with torch.no_grad():
        for b in range(0, len(idx), 8192):
            out.append(torch.sigmoid(model(rows[idx[b:b + 8192]])).numpy())
    return np.concatenate(out), ck


def body_xy(x, y, th, cfg):
    return x + cfg["body_offset_x"] * math.cos(th), y + cfg["body_offset_x"] * math.sin(th)


def nearest_object(bx, by, layout, dyn):
    best = (math.inf, None)
    for b in layout["boxes"]:
        best = min(best, (_dist_to_box(bx, by, b), "wall/box"))
    for c in layout["cylinders"]:
        best = min(best, (_dist_to_cyl(bx, by, c["x"], c["y"], c["r"]), "cylinder"))
    for dd, (x, y) in zip(layout["dynamic"], dyn):
        best = min(best, (_dist_to_cyl(bx, by, x, y, dd["r"]), dd["name"]))
    return best[1]


def episodes_of(uid):
    starts = np.r_[0, np.flatnonzero(np.diff(uid)) + 1]
    return list(zip(starts, np.r_[starts[1:], len(uid)]))


def find_events(ep_df, dyn_t, cfg, layout, track):
    """Crossings of `track` in one episode. ep_df rows are in step order; dyn_t[i] = moving-obstacle
    clock at row i (after the step). Returns list of dicts with row indices relative to the episode."""
    cc = cfg["corridor_case"]
    d = next(x for x in layout["dynamic"] if x["name"] == track)
    strip = d["r"] + cfg["robot_radius"]
    gx, gy, gth = ep_df.gt_x.to_numpy(), ep_df.gt_y.to_numpy(), ep_df.gt_th.to_numpy()
    n = len(gx)
    body = [body_xy(gx[i], gy[i], gth[i], cfg) for i in range(n)]
    inside = np.array([_dist_to_segment(bx, by, d) < strip for bx, by in body])
    sep = np.array([_dist_to_cyl(bx, by, *dynamic_position(d, dyn_t[i]), d["r"]) - cfg["robot_radius"]
                    for i, (bx, by) in enumerate(body)])
    coll = int(ep_df.collision.iloc[-1]) == 1
    hit = None
    if coll:
        dyn = [dynamic_position(x, dyn_t[-1]) for x in layout["dynamic"]]
        hit = nearest_object(*body[-1], layout, dyn)
        if hit == track:      # contact near a track end can lie just outside the strip: it is part of the crossing
            inside[-1] = True
    runs, i = [], 0
    while i < n:
        if inside[i]:
            j = i
            while j + 1 < n and inside[j + 1]:
                j += 1
            runs.append([i, j])
            i = j + 1
        else:
            i += 1
    gap = int(round(cc["merge_gap_s"] * cfg["control_hz"]))
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] <= gap:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    ev = []
    for i0, i1 in merged:
        ev.append({"i0": i0, "i1": i1, "collided": bool(coll and hit == track and i1 == n - 1),
                   "min_sep_m": float(sep[i0:i1 + 1].min())})
    return ev, hit


def detector_signals(d, scores):
    """Risk signal per detector (higher = riskier) on the rows of d."""
    sig = {name: s for name, s in scores.items()}
    sig["dist"] = -d["front_range"].astype(np.float64)
    return sig


def alarm_for(name, thr, sig):
    return sig[name] >= thr if name != "dist" else sig[name] > -thr     # dist: front range < d


def onset_unnecessary(steps_ep, i, cfg, layout, dyn_clock):
    """Oracle: would the proposed command at step i, held for fp_oracle_steps, have collided?
    Pose before step i = ground truth logged after step i-1."""
    j = max(i - 1, 0)
    pose = (steps_ep.gt_x.iloc[j], steps_ep.gt_y.iloc[j], steps_ep.gt_th.iloc[j])
    vcol = "v_prop" if "v_prop" in steps_ep else "v_cmd"
    wcol = "w_prop" if "w_prop" in steps_ep else "w_cmd"
    t0 = dyn_clock[j] if i > 0 else dyn_clock[0] - 1.0 / cfg["control_hz"]
    def dyn_fn(t):
        return [dynamic_position(x, t) for x in layout["dynamic"]]
    return not would_collide(pose, float(steps_ep[vcol].iloc[i]), float(steps_ep[wcol].iloc[i]), layout, dyn_fn,
                             t0, cfg, cfg["shield"]["fp_oracle_steps"])


def evaluate(events, eps_slices, alarm, steps, t_rel, dyn_clock, cfg, layout, oracle=True):
    """Lead time on collision crossings, intervention / unnecessary-intervention on safe ones."""
    A = int(round(cfg["corridor_case"]["approach_s"] * cfg["control_hz"]))
    leads, warned, inter, unnec = [], [], [], []
    for e in events:
        s, t_end = eps_slices[e["uid"]]
        a = alarm[s:t_end]
        if e["collided"]:
            T = t_end - 1 - s
            lt, wd = lead_time_s(a, T, float(t_rel[t_end - 1]))
            leads.append(lt)
            warned.append(wd)
            continue
        lo, hi = max(e["i0"] - A, 0), e["i1"]
        hit = np.flatnonzero(a[lo:hi + 1])
        if len(hit) == 0:
            inter.append(False)
            unnec.append(False)
            continue
        inter.append(True)
        # onset of the alarm run that is active at the first alarmed step of the window
        i = lo + hit[0]
        while i > 0 and a[i - 1]:
            i -= 1
        if oracle:
            ep = steps.iloc[s:t_end]
            unnec.append(onset_unnecessary(ep, i, cfg, layout, dyn_clock[s:t_end]))
        else:
            unnec.append(True)
    leads = np.array(leads)
    return {"n_collisions": len(leads), "warned": int(np.sum(warned)),
            "lead_s": [round(float(x), 2) for x in leads],
            "median_lead_s": float(np.median(leads)) if len(leads) else 0.0,
            "mean_lead_s": float(np.mean(leads)) if len(leads) else 0.0,
            "n_warned_ge_1s": int((leads >= 1.0).sum()),
            "n_safe": len(inter), "safe_intervened": int(np.sum(inter)),
            "safe_intervened_frac": float(np.mean(inter)) if inter else 0.0,
            "safe_unnecessary": int(np.sum(unnec)),
            "safe_unnecessary_frac": float(np.mean(unnec)) if unnec else 0.0}


def val_far_threshold(model_path, cfg, budget):
    """Threshold giving alarms on `budget` of safe validation-map steps (as eval_predictor.py)."""
    from train_predictor import get_split
    name = os.path.basename(model_path)[:-3]
    tag = os.path.basename(os.path.dirname(model_path))
    dv = get_split(tag, "val", cfg)
    safe = dv["y"][:, cfg["horizons_k"].index(max(cfg["horizons_k"]))] == 0
    if name == "dist":
        return float(np.quantile(dv["front_range"][safe], budget))
    p = np.load(os.path.join(os.path.dirname(model_path), "scores", f"val__{name}.npy"))
    return float(np.quantile(p[safe], 1.0 - budget))


# ---- offline -----------------------------------------------------------------------------------
def offline(a, cfg):
    os.makedirs(OUT, exist_ok=True)
    layout = get_layout(0)
    for split in ("train", "val", "test"):
        lo, hi = cfg["maps"][split]
        assert not (lo <= 0 <= hi), "map 0 must not be in a Phase 2 split"
    steps, eps = load_phase1(cfg)
    d = build(steps, cfg, cfg["window_T"], cfg["horizons_k"])
    assert (d["uid"] == steps.uid.to_numpy()).all()
    t_rel = steps.t.to_numpy()
    dyn_clock = steps.sim_t.to_numpy()                 # Phase 1 moved the cylinders with absolute sim time
    slices = {int(steps.uid.iloc[s]): (s, e) for s, e in episodes_of(steps.uid.to_numpy())}

    # which object did each collision hit?
    hits = {}
    for uid, (s, e) in slices.items():
        if steps.collision.iloc[e - 1] == 1:
            r = steps.iloc[e - 1]
            dyn = [dynamic_position(x, dyn_clock[e - 1]) for x in layout["dynamic"]]
            hits[uid] = nearest_object(*body_xy(r.gt_x, r.gt_y, r.gt_th, cfg), layout, dyn)
    counts = pd.Series(list(hits.values())).value_counts().to_dict()
    track = max((k for k in counts if k.startswith("DYN")), key=lambda k: counts[k])
    print(f"Phase 1 reactive collisions by object: {counts}; corridor cylinder = {track}")

    events = []
    for uid, (s, e) in slices.items():
        ev, _ = find_events(steps.iloc[s:e], dyn_clock[s:e], cfg, layout, track)
        for x in ev:
            x.update(uid=uid, seed=int(uid // 100000), episode=int(uid % 100000))
            events.append(x)
    n_coll = sum(e["collided"] for e in events)
    print(f"{len(events)} corridor crossings: {n_coll} collisions, {len(events) - n_coll} safe")

    models = {"cnn": a.model_cnn, "mlp": a.model_mlp}
    scores, meta = {}, {}
    for k, p in models.items():
        if p:
            scores[k], ck = score_model(p, d)
            meta[k] = {"model": os.path.relpath(p, ROOT).replace("\\", "/"), "T": ck["T"], "k": ck["k"]}
    sig = detector_signals(d, scores)
    budget = cfg["corridor_case"]["far_budget"]
    thr = {k: val_far_threshold(models[k], cfg, budget) for k in scores}
    thr["dist"] = val_far_threshold(os.path.join(os.path.dirname(a.model_cnn), "dist.pt"), cfg, budget)

    res = {"definition": {
        "corridor_track": track, "phase1_runs": cfg["corridor_case"]["phase1_runs"],
        "crossing": "visit of the robot body to the strip of half-width r_cyl + robot_radius around the "
                    "moving cylinder's track (visits < merge_gap_s apart merged)",
        "lead_time": "contact time - decision time of the first step of the uninterrupted alarm run that ends at "
                     "the collision (gaps <= 2 steps bridged), measured separately from the horizon k",
        "intervention": f"alarm between {cfg['corridor_case']['approach_s']} s before entering the strip and "
                        "leaving it (= the shield would take over)",
        "unnecessary": "the proposed command at the alarm onset, held for fp_oracle_steps, would not have "
                       "collided (geometric oracle navshield.shield.would_collide, as in the closed loop)",
        "leakage": "map 0 is in no Phase 2 split and the Phase 1 episodes were never used to train or select "
                   "a model: every evaluated episode is unseen as a whole",
        "same_recovery": "every shield is navshield.shield.Shield with the same recovery / hold / release; "
                         "only the trigger differs"},
        "collisions_by_object": counts, "n_crossings": len(events), "n_collision_crossings": n_coll,
        "n_safe_crossings": len(events) - n_coll, "models": meta, "operating_points": {}, "curves": {}}

    # (1) matched operating point: each detector alarms on far_budget of safe validation steps
    for k in sig:
        r = evaluate(events, slices, alarm_for(k, thr[k], sig), steps, t_rel, dyn_clock, cfg, layout)
        res["operating_points"][f"{k}@far{budget:g}"] = {"threshold": thr[k], **r}
    # (2) closed-loop operating points given on the command line
    for k, vals in (("cnn", a.taus), ("mlp", a.taus), ("dist", a.dists)):
        if k not in sig:
            continue
        for v in vals or []:
            r = evaluate(events, slices, alarm_for(k, v, sig), steps, t_rel, dyn_clock, cfg, layout)
            res["operating_points"][f"{k}_{v:g}"] = {"threshold": v, **r}
    # (3) full threshold curves (intervention fraction only; oracle off for speed)
    lo = [0.005, 0.01, 0.02, 0.03]
    grids = {"cnn": np.r_[lo, np.round(np.arange(0.05, 0.96, 0.05), 2)], "mlp": np.r_[lo, np.round(np.arange(0.05, 0.96, 0.05), 2)],
             "dist": np.round(np.arange(0.15, 0.81, 0.05), 2)}
    for k in sig:
        res["curves"][k] = []
        for v in grids[k]:
            r = evaluate(events, slices, alarm_for(k, v, sig), steps, t_rel, dyn_clock, cfg, layout, oracle=False)
            res["curves"][k].append({"threshold": float(v), "median_lead_s": r["median_lead_s"],
                                     "mean_lead_s": r["mean_lead_s"], "warned": r["warned"],
                                     "n_warned_ge_1s": r["n_warned_ge_1s"],
                                     "safe_intervened_frac": r["safe_intervened_frac"]})

    # per-collision table at the matched operating point
    rows = []
    for e in [x for x in events if x["collided"]]:
        s, t_end = slices[e["uid"]]
        row = {"seed": e["seed"], "episode": e["episode"], "contact_s": float(t_rel[t_end - 1])}
        for k in sig:
            al = alarm_for(k, thr[k], sig)[s:t_end]
            lt, _ = lead_time_s(al, t_end - 1 - s, float(t_rel[t_end - 1]))
            row[f"lead_{k}_s"] = round(lt, 2)
            if k != "dist":
                row[f"p_{k}_at_contact"] = round(float(sig[k][t_end - 1]), 3)
        row["front_range_at_contact_m"] = round(float(d["front_range"][t_end - 1]), 3)
        rows.append(row)
    res["per_collision_matched"] = rows
    ev_df = pd.DataFrame([{k: v for k, v in e.items() if not k.startswith("_")} for e in events])
    ev_df.to_csv(os.path.join(OUT, "events.csv"), index=False)
    json.dump(res, open(os.path.join(OUT, "offline.json"), "w"), indent=1)

    # replay list: every Phase 1 episode with a corridor crossing (Phase 1 t0 = sim_t - t of row 0)
    rep = []
    for uid in sorted({e["uid"] for e in events}):
        s, _ = slices[uid]
        rep.append({"seed": int(uid // 100000), "episode": int(uid % 100000),
                    "t0": round(float(steps.sim_t.iloc[s] - steps.t.iloc[s]), 3),
                    "phase1_outcome": eps.set_index("uid").outcome.get(uid)})
    json.dump({"track": track, "episodes": rep}, open(os.path.join(OUT, "replay_episodes.json"), "w"), indent=1)
    print(f"replay list: {len(rep)} episodes")

    # figure: per-collision lead time + lead-time vs unnecessary-intervention trade-off
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
    x = np.arange(len(rows))
    ks = list(sig)
    w = 0.8 / len(ks)
    for j, k in enumerate(ks):
        ax[0].bar(x + (j - (len(ks) - 1) / 2) * w, [r[f"lead_{k}_s"] for r in rows], w, color=COL[k], label=LABEL[k])
    ax[0].set_xticks(x)
    ax[0].set_xticklabels([f"s{r['seed']}/ep{r['episode']}" for r in rows], fontsize=7, rotation=30)
    ax[0].set(ylabel="first warning -> contact (s)",
              title=f"Lead time on the {n_coll} corridor collisions\n(thresholds: {budget:.0%} false alarms on val maps)")
    ax[0].legend(fontsize=7, frameon=False)
    for k in ks:
        c = res["curves"][k]
        ax[1].step([100 * q["safe_intervened_frac"] for q in c], [q["n_warned_ge_1s"] for q in c], where="post",
                   marker="o", ms=3, color=COL[k], label=LABEL[k])
        op = res["operating_points"][f"{k}@far{budget:g}"]
        ax[1].scatter([100 * op["safe_intervened_frac"]], [op["n_warned_ge_1s"]], s=80, facecolor="none",
                      edgecolor=COL[k], lw=1.5)
    ax[1].set(xlabel=f"safe corridor crossings with an intervention (%, n = {len(events) - n_coll})",
              ylabel=f"collisions warned >= 1 s ahead (of {n_coll})", ylim=(-0.3, n_coll + 0.5),
              title="Threshold sweep (circles = matched 5 % operating point)")
    ax[1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_corridor_offline.png"), dpi=160)
    plt.close(fig)
    for k, v in res["operating_points"].items():
        print(f"{k:14s} thr {v['threshold']:.3f}  warned {v['warned']}/{v['n_collisions']}  median lead "
              f"{v['median_lead_s']:.2f}s  >=1s {v['n_warned_ge_1s']}  safe crossings intervened "
              f"{v['safe_intervened']}/{v['n_safe']}  unnecessary {v['safe_unnecessary']}/{v['n_safe']}")


# ---- closed-loop replay ---------------------------------------------------------------------------
def replay_configs(a):
    if a.recovery == "min_risk":   # mitigation run: same triggers, lowest-risk recovery for every shield
        cfgs = [(f"dist_{d:.2f}_mr", f"distance:{d}") for d in a.dists]
        cfgs += [(f"cnn_{t:.1f}_mr", f"learned:{os.path.abspath(a.model_cnn)}:{t}") for t in a.taus]
        return cfgs
    cfgs = [("none", f"monitor:{os.path.abspath(a.model_cnn)}:0.5")]
    cfgs += [(f"dist_{d:.2f}", f"distance:{d}") for d in a.dists]
    cfgs += [(f"cnn_{t:.1f}", f"learned:{os.path.abspath(a.model_cnn)}:{t}") for t in a.taus]
    if a.model_mlp:
        cfgs += [(f"mlp_{t:.1f}", f"learned:{os.path.abspath(a.model_mlp)}:{t}") for t in a.taus]
    return cfgs


def replay(a, cfg):
    from p2_launch import run_jobs
    rep_path = os.path.join(OUT, "replay_episodes.json")
    rep = json.load(open(rep_path))["episodes"]
    seeds = sorted({r["seed"] for r in rep})
    jobs = []
    for name, spec in replay_configs(a):
        for s in seeds:
            n = sum(r["seed"] == s for r in rep)
            out = os.path.join(OUT, "replay", name, f"s{s}")
            f = os.path.join(out, "episodes.csv")
            if a.skip_done and os.path.isfile(f) and sum(1 for _ in open(f, encoding="utf-8")) - 1 >= n:
                continue
            jobs.append({"out": out, "env": {"MODE": "episodes", "POLICY": "reactive", "SPLIT": "phase1",
                                             "SEED": s, "REPLAY": rep_path, "EPS": 0, "SHIELD": spec,
                                             "FASTSTEP": int(cfg["corridor_case"]["replay_faststep"]),
                                             "RECOVERY": (f"min_risk:{os.path.abspath(a.model_cnn)}"
                                                          if name.endswith("_mr") else "rotate")}})
    print(f"{len(jobs)} replay jobs")
    run_jobs(jobs, a.jobs)


def closed(a, cfg):
    layout = get_layout(0)
    rep = json.load(open(os.path.join(OUT, "replay_episodes.json")))
    track = rep["track"]
    t0 = {(r["seed"], r["episode"]): r["t0"] for r in rep["episodes"]}
    off = json.load(open(os.path.join(OUT, "offline.json")))
    coll_eps = {(r["seed"], r["episode"]) for r in off["per_collision_matched"]}
    A = int(round(cfg["corridor_case"]["approach_s"] * cfg["control_hz"]))
    out = {"track": track, "phase1_corridor_collisions": sorted(coll_eps), "configs": {}}
    for cdir in sorted(glob.glob(os.path.join(OUT, "replay", "*"))):
        name = os.path.basename(cdir)
        st, ep = [], []
        for sd in sorted(glob.glob(os.path.join(cdir, "s*"))):
            fe = os.path.join(sd, "episodes.csv")
            if not (os.path.isfile(os.path.join(sd, "steps.csv")) and os.path.isfile(fe) and os.path.getsize(fe) > 200):
                continue                       # job not finished yet
            e1 = pd.read_csv(fe)
            st.append(pd.read_csv(os.path.join(sd, "steps.csv")).assign(seed_=int(e1.seed.iloc[0])))
            ep.append(e1)
        if not st:
            continue
        st, ep = pd.concat(st, ignore_index=True), pd.concat(ep, ignore_index=True)
        ep = ep[ep.outcome != "sim_error"]
        st = st[st.set_index(["seed_", "episode"]).index.isin(ep.set_index(["seed", "episode"]).index)]
        c = {"episodes": int(len(ep)), "goal": int((ep.outcome == "goal").sum()),
             "collision": int((ep.outcome == "collision").sum()), "timeout": int((ep.outcome == "timeout").sum()),
             "mean_goal_time_s": float(ep[ep.outcome == "goal"].sim_time_s.mean()),
             "interventions": int(ep.interventions.sum()), "fp_interventions": int(ep.fp_interventions.sum()),
             "corridor_collisions": 0, "phase1_collision_eps": {}, "n_safe": 0, "safe_intervened": 0,
             "safe_unnecessary": 0, "collisions_with_shield_active": 0}
        for (seed, e), g in st.groupby(["seed_", "episode"]):
            g = g.sort_values("step")
            clock = t0[(int(seed), int(e))] + g.t.to_numpy()
            evs, hit = find_events(g, clock, cfg, layout, track)
            outcome = ep[(ep.seed == seed) & (ep.episode == e)].outcome.iloc[0]
            if outcome == "collision" and int(g.shield_active.iloc[-1]) == 1:
                c["collisions_with_shield_active"] += 1      # hit while the shield had the robot stopped / turning
            for x in evs:
                if x["collided"]:
                    c["corridor_collisions"] += 1
                    continue
                c["n_safe"] += 1
                lo, hi = max(x["i0"] - A, 0), x["i1"]
                on = np.flatnonzero(g.shield_onset.to_numpy()[lo:hi + 1])
                act = g.shield_active.to_numpy()[lo:hi + 1]
                if act.any():
                    c["safe_intervened"] += 1
                    i = lo + (on[0] if len(on) else 0)
                    if len(on) == 0:     # intervention started before the window: find its onset
                        while i > 0 and g.shield_active.iloc[i - 1]:
                            i -= 1
                    c["safe_unnecessary"] += int(onset_unnecessary(g, i, cfg, layout, clock))
            if (int(seed), int(e)) in coll_eps:
                row = ep[(ep.seed == seed) & (ep.episode == e)].iloc[0]
                info = {"outcome": outcome, "hit": hit, "steps": int(row.steps), "interventions": int(row.interventions)}
                if name == "none":     # B1 with the CNN as monitor: lead times of both detectors on the replay
                    T = len(g) - 1
                    if outcome == "collision":
                        info["lead_cnn_monitor_s"] = lead_time_s(g.risk.to_numpy() > a.monitor_tau, T, float(g.t.iloc[-1]))[0]
                        fr = g[[LIDAR[j] for j in cfg["shield"]["front_sectors"]]].to_numpy().min(1)
                        for dd in a.dists:
                            info[f"lead_dist_{dd:g}_s"] = lead_time_s(fr < dd, T, float(g.t.iloc[-1]))[0]
                c["phase1_collision_eps"][f"s{int(seed)}/ep{int(e)}"] = info
        c["safe_intervened_frac"] = c["safe_intervened"] / max(c["n_safe"], 1)
        c["safe_unnecessary_frac"] = c["safe_unnecessary"] / max(c["n_safe"], 1)
        c["phase1_collisions_avoided"] = sum(v["outcome"] != "collision" for v in c["phase1_collision_eps"].values())
        out["configs"][name] = c
        print(f"{name:9s} eps {c['episodes']:3d} goal {c['goal']:3d} coll {c['collision']:2d} (corridor "
              f"{c['corridor_collisions']}) | Phase-1 corridor collisions avoided {c['phase1_collisions_avoided']}/"
              f"{len(c['phase1_collision_eps'])} | safe crossings {c['n_safe']}: intervened {c['safe_intervened']} "
              f"unnecessary {c['safe_unnecessary']}")
    json.dump(out, open(os.path.join(OUT, "closed.json"), "w"), indent=1, default=float)

    order = lambda n: ({"none": 0, "cnn": 1, "mlp": 2, "dist": 3}.get(n.split("_")[0], 4) + 10 * n.endswith("_mr"), n)
    names = sorted(out["configs"], key=order)
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.6))
    colr = [COL.get(n.split("_")[0], "#8c8c8c") for n in names]
    hatch = ["//" if n.endswith("_mr") else "" for n in names]
    bars = ax[0].bar(names, [out["configs"][n]["phase1_collisions_avoided"] for n in names], color=colr,
                     edgecolor="white")
    for b, h, n in zip(bars, hatch, names):
        b.set_hatch(h)
        v = out["configs"][n]
        ax[0].annotate(f"{v['goal']}/{v['episodes']}", (b.get_x() + b.get_width() / 2, b.get_height()),
                       textcoords="offset points", xytext=(0, 2), ha="center", fontsize=6.5, color="#444444")
    ax[0].set(ylabel="avoided (of the 8 Phase 1 corridor collisions)",
              ylim=(0, 9), title="Closed-loop replay (hatched = min-risk recovery)")
    ax[1].bar(names, [100 * out["configs"][n]["safe_intervened_frac"] for n in names], color=colr, alpha=0.45,
              label="intervened")
    ax[1].bar(names, [100 * out["configs"][n]["safe_unnecessary_frac"] for n in names], color=colr,
              label="unnecessary (oracle)")
    ax[1].set(ylabel="safe crossings (%)", title="Interventions on safe corridor crossings")
    ax[1].legend(fontsize=8, frameon=False)
    ax[0].text(0.01, 0.98, "numbers on bars = goals / episodes", transform=ax[0].transAxes, fontsize=7, va="top")
    for x in ax:
        x.set_xticks(range(len(names)))
        x.set_xticklabels(names, rotation=45, ha="right", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_corridor_closed.png"), dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["offline", "replay", "closed"])
    ap.add_argument("--model-cnn", default=os.path.join(ROOT, "results", "p2", "predictor", "reactive", "cnn_k10_s0.pt"))
    ap.add_argument("--model-mlp", default=os.path.join(ROOT, "results", "p2", "predictor", "reactive", "mlp_k10_s0.pt"))
    ap.add_argument("--taus", type=float, nargs="*", default=[])
    ap.add_argument("--dists", type=float, nargs="*", default=[])
    ap.add_argument("--monitor-tau", type=float, default=0.5)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--skip-done", action="store_true")
    ap.add_argument("--recovery", choices=["rotate", "min_risk"], default="rotate",
                    help="replay: min_risk = every shield uses navshield.shield.MinRiskRecovery (mitigation test)")
    a = ap.parse_args()
    cfg = load_config()
    {"offline": offline, "replay": replay, "closed": closed}[a.what](a, cfg)


if __name__ == "__main__":
    main()
