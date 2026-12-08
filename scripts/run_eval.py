"""Closed-loop evaluation jobs in Webots.

  python scripts/run_eval.py ckpt                       # Stage-1 checkpoint selection on the VALIDATION maps
  python scripts/run_eval.py sweep --policy dqn:<ckpt> --model-cnn <pt> --model-mlp <pt> [--eps 0.0] [--tag clean]
      Week 5 threshold sweep on the TEST maps (TA feedback 3: matched conditions). Every
      configuration -- no shield (B1), distance shield (B2, sweep d), learned CNN shield (sweep tau),
      learned T = 1 shield (B3, sweep tau) -- runs the same seeds, hence the same maps, start/goal
      pairs, moving-obstacle phases and policy-noise draws, and all shields share one recovery /
      release implementation (navshield/shield.py).
"""
import argparse
import glob
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from navshield import load_config  # noqa: E402
from p2_launch import run_jobs  # noqa: E402

EVAL_SEEDS = [101, 102, 103]


def ckpt_jobs(n_eps, last):
    jobs = []
    for run in sorted(glob.glob(os.path.join(ROOT, "results", "p2", "dqn", "*"))):
        cks = sorted(glob.glob(os.path.join(run, "dqn_*k.pt")))[-last:] + glob.glob(os.path.join(run, "dqn_final.pt"))
        for ck in cks:
            name = os.path.basename(run) + "_" + os.path.basename(ck)[:-3]
            jobs.append({"out": os.path.join(ROOT, "results", "p2", "ckpt_eval", name),
                         "env": {"MODE": "episodes", "POLICY": "dqn:" + ck, "SPLIT": "val", "SEED": 55,
                                 "EPISODES": n_eps, "STEPLOG": 0}})
    jobs.append({"out": os.path.join(ROOT, "results", "p2", "ckpt_eval", "reactive"),
                 "env": {"MODE": "episodes", "POLICY": "reactive", "SPLIT": "val", "SEED": 55,
                         "EPISODES": n_eps, "STEPLOG": 0}})
    return jobs


def sweep_jobs(a, cfg):
    sc = cfg["shield"]
    configs = [("none", "none")]
    configs += [(f"dist_{d:.2f}", f"distance:{d}") for d in sc["distance_d"]]
    if a.model_cnn:
        configs += [(f"cnn_{t:.1f}", f"learned:{os.path.abspath(a.model_cnn)}:{t}") for t in sc["taus"]]
    if a.model_mlp:
        configs += [(f"mlp_{t:.1f}", f"learned:{os.path.abspath(a.model_mlp)}:{t}") for t in sc["taus"]]
    if a.only:
        configs = [c for c in configs if c[0] in a.only]
    pol = a.policy if not a.policy.startswith("dqn:") else "dqn:" + os.path.abspath(a.policy[4:])
    jobs = []
    for name, spec in configs:
        for seed in EVAL_SEEDS:
            jobs.append({"out": os.path.join(ROOT, "results", "p2", "sweep", a.tag, name, f"s{seed}"),
                         "env": {"MODE": "episodes", "POLICY": pol, "SPLIT": "test", "SEED": seed,
                                 "EPISODES": a.episodes, "EPS": a.eps, "SHIELD": spec, "STEPLOG": 0}})
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["ckpt", "sweep"])
    ap.add_argument("--policy")
    ap.add_argument("--model-cnn")
    ap.add_argument("--model-mlp")
    ap.add_argument("--eps", default="0")
    ap.add_argument("--tag", default="clean")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--last", type=int, default=4)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--skip-done", action="store_true", help="skip jobs whose episodes.csv is complete (resume)")
    a = ap.parse_args()
    cfg = load_config()
    jobs = ckpt_jobs(a.episodes, a.last) if a.what == "ckpt" else sweep_jobs(a, cfg)
    if a.skip_done:   # every job is deterministic in (config, seed), so a complete job is reusable
        def complete(j):
            f = os.path.join(j["out"], "episodes.csv")
            return os.path.isfile(f) and sum(1 for _ in open(f, encoding="utf-8")) - 1 >= int(j["env"]["EPISODES"])
        jobs = [j for j in jobs if not complete(j)]
    print(f"{len(jobs)} jobs")
    run_jobs(jobs, a.jobs)


if __name__ == "__main__":
    main()
