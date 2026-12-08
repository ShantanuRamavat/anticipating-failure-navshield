"""Stage 1, mitigation for slow Webots training: pre-train the DQN in the vectorised 2D twin.

Same DQNAgent, same training loop as controllers/phase2_controller (train_dqn mode), same
training maps; greedy evaluation on the validation maps after every checkpoint.

  python scripts/pretrain_dqn_2d.py                -> results/p2/dqn2d/s<seed>/
  python scripts/pretrain_dqn_2d.py --seeds 0 --steps 50000
The best validation checkpoint is then fine-tuned in Webots (scripts/train_dqn.py --init ...).
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def evaluate(policy_fn, cfg, split, n, seed=0):
    from navshield.maps import get_layout, split_maps
    from navshield.sim2d_fast import FastSim2D
    env = FastSim2D(cfg, get_layout, split_maps(cfg, split), seed=seed)
    res = {"goal": 0, "collision": 0, "timeout": 0}
    for ep in range(n):
        obs = env.reset(ep, choose_map="cycle")
        while True:
            obs, _, done, trunc, info = env.step(policy_fn(obs))
            if done or trunc:
                res[info["outcome"]] += 1
                break
    return {k: v / n for k, v in res.items()}


def train(args):
    seed, total, out_dir, over = args
    import torch
    torch.set_num_threads(1)
    from navshield import load_config
    from navshield.dqn import DQNAgent
    from navshield.maps import get_layout, split_maps
    from navshield.sim2d_fast import FastSim2D
    cfg = load_config()
    cfg["dqn"].update(over)
    pc = cfg["sim2d_pretrain"]
    env = FastSim2D(cfg, get_layout, split_maps(cfg, "train"), seed=seed + 1000)
    agent = DQNAgent(cfg, seed)
    os.makedirs(out_dir, exist_ok=True)
    json.dump({"dqn": cfg["dqn"], "sim2d_pretrain": pc, "total_steps": total},
              open(os.path.join(out_dir, "dqn_config.json"), "w"), indent=2)
    log = open(os.path.join(out_dir, "train_episodes.csv"), "w", encoding="utf-8")
    log.write("episode,map_id,env_steps,epsilon,steps,outcome,return,loss,q_mean,wall_s\n")
    evlog = []
    t0, ep, next_ck = time.time(), 0, cfg["dqn"]["checkpoint_every"]
    while agent.steps < total:
        obs = env.reset(ep)
        ret, outcome = 0.0, "timeout"
        while True:
            a = agent.act(obs, agent.epsilon())
            obs2, r, done, trunc, info = env.step(a)
            agent.observe(obs, a, r, obs2, done)
            ret += r
            obs = obs2
            if done or trunc:
                outcome = info["outcome"]
                break
        log.write(f"{ep},{env.map_id},{agent.steps},{agent.epsilon():.4f},{env.steps},{outcome},{ret:.3f},"
                  f"{agent.last_loss:.5f},{agent.last_q:.4f},{time.time() - t0:.1f}\n")
        ep += 1
        if agent.steps >= next_ck or agent.steps >= total:
            name = f"dqn_{agent.steps // 1000:04d}k.pt" if agent.steps < total else "dqn_final.pt"
            agent.save(os.path.join(out_dir, name))
            ev = evaluate(agent.greedy, cfg, "val", pc["eval_episodes"])
            evlog.append({"ckpt": name, "env_steps": agent.steps, **ev})
            json.dump(evlog, open(os.path.join(out_dir, "val_eval.json"), "w"), indent=1)
            print(f"[2d s{seed}] {agent.steps:7d} steps eps {agent.epsilon():.2f} val goal {ev['goal']:.2f} "
                  f"coll {ev['collision']:.2f} timeout {ev['timeout']:.2f} ({time.time() - t0:.0f}s)", flush=True)
            log.flush()
            next_ck += cfg["dqn"]["checkpoint_every"]
    log.close()
    return out_dir


if __name__ == "__main__":
    from navshield import load_config
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=cfg["sim2d_pretrain"]["seeds"])
    ap.add_argument("--steps", type=int, default=cfg["sim2d_pretrain"]["total_steps"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--dqn", action="append", default=[],
                    help='JSON overrides of cfg["dqn"]; several --dqn flags = several variants (name from "_name")')
    a = ap.parse_args()
    variants = [json.loads(v) for v in a.dqn] or [{}]
    jobs = []
    for v in variants:
        name = v.pop("_name", "")
        for s in a.seeds:
            jobs.append((s, a.steps, os.path.join(ROOT, "results", "p2", "dqn2d", f"{name}{a.tag}s{s}"), v))
    with Pool(len(jobs)) as p:
        for d in p.imap_unordered(train, jobs):
            print("done", d, flush=True)
