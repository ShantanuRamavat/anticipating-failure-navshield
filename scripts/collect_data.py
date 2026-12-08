"""Week 3: collect Stage-1 rollouts for the predictor, split by map (TA feedback 1).

Each episode draws eps from cfg.data.eps_levels (0 / 0.1 / 0.2 / 0.3) and has random recovery
manoeuvres injected, so collisions are frequent enough and the v = 0 rotations the shield
executes are inside the training distribution.

  python scripts/collect_data.py --policy dqn:results/p2/dqn/s0/dqn_final.pt --tag dqn \
      --train 1600 --val 200 --test 400 --jobs 10
Output: results/p2/data/<tag>/<split>_<chunk>/{steps,episodes}.csv
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from p2_launch import run_jobs  # noqa: E402

SPLIT_SEED = {"train": 11, "val": 22, "test": 33}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--train", type=int, default=1600)
    ap.add_argument("--val", type=int, default=200)
    ap.add_argument("--test", type=int, default=400)
    ap.add_argument("--chunk", type=int, default=100)
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--skip-done", action="store_true", help="keep chunks whose episodes.csv is already complete")
    a = ap.parse_args()
    pol = a.policy
    if pol.startswith("dqn:"):
        pol = "dqn:" + os.path.abspath(pol[4:])
    jobs = []
    for split, n in (("train", a.train), ("val", a.val), ("test", a.test)):
        for start in range(0, n, a.chunk):
            jobs.append({"out": os.path.join(ROOT, "results", "p2", "data", a.tag, f"{split}_{start:05d}"),
                         "env": {"MODE": "episodes", "POLICY": pol, "SPLIT": split, "SEED": SPLIT_SEED[split],
                                 "EP_START": start, "EPISODES": min(a.chunk, n - start), "EPS": "levels",
                                 "INJECT": 1, "SHIELD": "none", "STEPLOG": 1}})
    if a.skip_done:   # chunks are deterministic in (split seed, episode ids), so a complete chunk is reusable
        def complete(j):
            f = os.path.join(j["out"], "episodes.csv")
            return os.path.isfile(f) and sum(1 for _ in open(f, encoding="utf-8")) - 1 >= j["env"]["EPISODES"]
        jobs = [j for j in jobs if not complete(j)]
    print(f"{len(jobs)} chunks to run")
    run_jobs(jobs, a.jobs)


if __name__ == "__main__":
    main()
