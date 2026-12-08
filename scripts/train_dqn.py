"""Train the Stage-1 DQN in Webots: several seeds / variants in parallel.

  python scripts/train_dqn.py [s0 s1 ...]          from scratch -> results/p2/dqn/<name>/
  python scripts/train_dqn.py --init <ckpt.pt> [--init <ckpt2.pt>] [--name ft]
      fine-tune checkpoints pre-trained in the 2D twin (scripts/pretrain_dqn_2d.py) with the
      cfg["sim2d_pretrain"]["finetune"] schedule -> results/p2/dqn/<name>_<i>/
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from navshield import load_config  # noqa: E402
from p2_launch import run_jobs  # noqa: E402

VARIANTS = {
    "s0": (0, {}),
    "s1": (1, {}),
    "s2": (2, {}),
    "s3_lr1e-4": (3, {"lr": 0.0001}),
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--init", action="append", default=[])
    ap.add_argument("--name", default="ft")
    a = ap.parse_args()
    if a.init:
        ft = load_config()["sim2d_pretrain"]["finetune"]
        over = {k: v for k, v in ft.items() if k != "total_steps"}
        jobs = [{"out": os.path.join(ROOT, "results", "p2", "dqn", f"{a.name}_{i}"),
                 "env": {"MODE": "train_dqn", "SEED": 10 + i, "DQN": json.dumps(over),
                         "DQN_INIT": os.path.abspath(p), "STEPS": ft["total_steps"]}}
                for i, p in enumerate(a.init)]
    else:
        names = a.names or list(VARIANTS)
        jobs = [{"out": os.path.join(ROOT, "results", "p2", "dqn", n),
                 "env": {"MODE": "train_dqn", "SEED": VARIANTS[n][0], "DQN": json.dumps(VARIANTS[n][1])}}
                for n in names]
    run_jobs(jobs, max_parallel=len(jobs))
