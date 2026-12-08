"""Run the Week-1 policies in the 2D fallback simulator (cross-check of the shared code).

  python scripts/run_sim2d.py --episodes 100 --seed 0
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from navshield import PROJECT_ROOT, load_config, load_layout  # noqa: E402
from navshield.policies import make_policy  # noqa: E402
from navshield.sim2d import Sim2D  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--episodes", type=int, default=100)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
cfg, lay = load_config(), load_layout()
res = {}
for pol_name in ("random", "reactive"):
    env, pol = Sim2D(cfg, lay, seed=a.seed), make_policy(pol_name, cfg, a.seed)
    counts = {"goal": 0, "collision": 0, "timeout": 0}
    for ep in range(a.episodes):
        obs, done, trunc = env.reset(ep), False, False
        pol.reset()
        while not (done or trunc):
            obs, r, done, trunc, info = env.step(pol.act(obs))
        counts[info["outcome"]] += 1
    res[pol_name] = {k: v / a.episodes for k, v in counts.items()}
    print(pol_name, res[pol_name], flush=True)
os.makedirs(os.path.join(PROJECT_ROOT, "results", "sim2d"), exist_ok=True)
with open(os.path.join(PROJECT_ROOT, "results", "sim2d", f"outcomes_s{a.seed}.json"), "w") as f:
    json.dump({"episodes": a.episodes, "seed": a.seed, "rates": res}, f, indent=2)
