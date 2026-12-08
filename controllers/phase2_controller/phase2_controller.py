"""Phase 2 Webots controller (Supervisor) on worlds/arena_p2.wbt.

Modes (environment variable NAVSHIELD_MODE):
  train_dqn  train the Stage-1 DQN on the training maps
             NAVSHIELD_SEED, NAVSHIELD_STEPS (optional override), NAVSHIELD_DQN (json overrides)
  episodes   run NAVSHIELD_EPISODES episodes (ids NAVSHIELD_EP_START ...) of NAVSHIELD_POLICY
             (reactive | dqn:<checkpoint>) on the maps of NAVSHIELD_SPLIT (train|val|test|map0)
             NAVSHIELD_EPS      float, or "levels" = cycle through cfg.data.eps_levels (data collection)
             NAVSHIELD_INJECT   1 = inject random recovery manoeuvres (data collection)
             NAVSHIELD_SHIELD   none | distance:<d> | learned:<model.pt>:<tau> | monitor:<model.pt>:<tau>
             NAVSHIELD_STEPLOG  0 = only episodes.csv (threshold sweeps)
             SPLIT=phase1 replays Phase 1 episodes on map 0 (corridor case study, TA comment 2):
             NAVSHIELD_REPLAY = json {"episodes": [{"seed", "episode", "t0"}, ...]}; the episodes of
             NAVSHIELD_SEED are run with the Phase 1 start / goal / moving-obstacle timing.
All randomness (map, start, goal, moving-obstacle phase, eps noise) is a function of
(seed, episode), so every shield configuration is tested under matched conditions.
"""
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p2arena import ROOT, Arena  # noqa: E402

import torch  # noqa: E402

from navshield.dqn import DQNAgent, DQNPolicy  # noqa: E402
from navshield.features import action_to_cmd, build_observation, cmd_to_wheels, goal_polar, reward  # noqa: E402
from navshield.logger import P2_EPISODE_FIELDS, P2_STEP_FIELDS, RunLogger  # noqa: E402
from navshield.maps import split_maps  # noqa: E402
from navshield.metrics import lead_time_s  # noqa: E402
from navshield.policies import make_policy  # noqa: E402
from navshield.shield import (MinRiskRecovery, Shield, WindowBuffer, make_detector, recovery_turn,  # noqa: E402
                              window_row, would_collide)

torch.set_num_threads(1)


def pool_for(cfg, split):
    return [0] if split == "map0" else split_maps(cfg, split)


def step_env(arena, v, w, goal, d_prev, prev_gt):
    """Execute (v, w) for one control step; return everything the loops need."""
    cfg = arena.cfg
    touched = arena.control_step(*cmd_to_wheels(v, w, cfg))
    if not arena.pose_ok():
        return None
    gt = arena.gt_pose()
    sectors = arena.sectors()
    clear = arena.body_clearance(gt)
    d_now = math.hypot(goal[0] - gt[0], goal[1] - gt[1])
    collided = touched or clear < cfg["collision_clearance"]
    reached = (not collided) and d_now < cfg["goal_tolerance"]
    # d_min is taken from the scan *after* the action, like d(t) (Phase 1 used the scan before it)
    r = reward(d_prev, d_now, float(sectors.min()), reached, collided, cfg)
    return dict(gt=gt, sectors=sectors, clear=clear, d_now=d_now, collided=collided, reached=reached, r=r,
                ds=math.hypot(gt[0] - prev_gt[0], gt[1] - prev_gt[1]))


# ---- mode: train_dqn ---------------------------------------------------------------------
def train_dqn(arena, seed, out_dir):
    cfg = arena.cfg
    over = json.loads(os.environ.get("NAVSHIELD_DQN", "{}") or "{}")
    cfg["dqn"].update(over)
    total = int(os.environ.get("NAVSHIELD_STEPS", cfg["dqn"]["total_steps"]))
    pool = split_maps(cfg, "train")
    agent = DQNAgent(cfg, seed)
    init = os.environ.get("NAVSHIELD_DQN_INIT", "")
    if init:   # fine-tune a checkpoint pre-trained in the 2D twin (scripts/pretrain_dqn_2d.py)
        ck = torch.load(init, map_location="cpu", weights_only=False)
        agent.q.load_state_dict(ck["state_dict"])
        agent.tgt.load_state_dict(ck["state_dict"])
        cfg["dqn"]["init_from"] = init
        print(f"[dqn s{seed}] initialised from {init}", flush=True)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "dqn_config.json"), "w") as f:
        json.dump(cfg["dqn"], f, indent=2)
    log = open(os.path.join(out_dir, "train_episodes.csv"), "w", encoding="utf-8")
    log.write("episode,map_id,env_steps,epsilon,steps,outcome,return,loss,q_mean,wall_s\n")
    t_wall, ep, next_ck = time.time(), 0, cfg["dqn"]["checkpoint_every"]
    while agent.steps < total:
        map_id, goal = arena.begin_episode(seed + 1000, ep, pool, choose_map="random")
        gt = arena.gt_pose()
        sectors = arena.sectors()
        d_prev = math.hypot(goal[0] - gt[0], goal[1] - gt[1])
        prev_a, ret, outcome = 2, 0.0, "timeout"
        obs = build_observation(sectors, arena.odom, goal, prev_a, cfg)
        for step in range(cfg["max_steps"]):
            a = agent.act(obs, agent.epsilon())
            res = step_env(arena, *action_to_cmd(a, cfg), goal, d_prev, gt)
            if res is None:
                outcome = "sim_error"
                break
            obs2 = build_observation(res["sectors"], arena.odom, goal, a, cfg)
            terminal = res["collided"] or res["reached"]
            agent.observe(obs, a, res["r"], obs2, terminal)
            ret += res["r"]
            obs, gt, d_prev, prev_a = obs2, res["gt"], res["d_now"], a
            if terminal:
                outcome = "collision" if res["collided"] else "goal"
                break
        log.write(f"{ep},{map_id},{agent.steps},{agent.epsilon():.4f},{step + 1},{outcome},{ret:.3f},"
                  f"{agent.last_loss:.5f},{agent.last_q:.4f},{time.time() - t_wall:.1f}\n")
        log.flush()
        if agent.steps >= next_ck:
            agent.save(os.path.join(out_dir, f"dqn_{agent.steps // 1000:04d}k.pt"))
            next_ck += cfg["dqn"]["checkpoint_every"]
        if ep % 20 == 0:
            print(f"[dqn s{seed}] ep {ep:5d} steps {agent.steps:7d} eps {agent.epsilon():.3f} {outcome:9s} "
                  f"ret {ret:7.1f} loss {agent.last_loss:.4f} q {agent.last_q:.2f} wall {time.time() - t_wall:.0f}s",
                  flush=True)
        ep += 1
    agent.save(os.path.join(out_dir, "dqn_final.pt"))
    log.close()


# ---- mode: episodes ----------------------------------------------------------------------
def make_base_policy(spec, cfg, seed):
    if spec.startswith("dqn:"):
        return DQNPolicy(spec[4:], len(cfg["angular_speeds"]))
    return make_policy(spec, cfg, seed)


def run_episodes(arena, out_dir):
    cfg = arena.cfg
    E = os.environ
    seed = int(E.get("NAVSHIELD_SEED", "0"))
    n_eps, ep0 = int(E.get("NAVSHIELD_EPISODES", "5")), int(E.get("NAVSHIELD_EP_START", "0"))
    split = E.get("NAVSHIELD_SPLIT", "test")
    replay = None
    if split == "phase1":
        with open(E["NAVSHIELD_REPLAY"], encoding="utf-8") as f:
            replay = {r["episode"]: r["t0"] for r in json.load(f)["episodes"] if r["seed"] == seed}
        ep_ids = sorted(replay)
    else:
        ep_ids = list(range(ep0, ep0 + n_eps))
    pool = pool_for(cfg, split) if replay is None else [0]
    pol_spec = E.get("NAVSHIELD_POLICY", "reactive")
    eps_spec = E.get("NAVSHIELD_EPS", "0")
    inject = E.get("NAVSHIELD_INJECT", "0") == "1"
    shield_spec = E.get("NAVSHIELD_SHIELD", "none")
    steplog = E.get("NAVSHIELD_STEPLOG", "1") == "1"
    policy = make_base_policy(pol_spec, cfg, seed)
    monitor = shield_spec.startswith("monitor:")      # evaluate the predictor, never override (video)
    det = make_detector(shield_spec.replace("monitor:", "learned:", 1), cfg)
    rec_spec = E.get("NAVSHIELD_RECOVERY", "rotate")       # rotate | min_risk:<model.pt>
    recovery = None
    if rec_spec.startswith("min_risk:"):
        from navshield.predictor import load_scorer
        recovery = MinRiskRecovery(load_scorer(rec_spec.split(":", 1)[1]), cfg)
    shield = Shield(det, cfg, recovery) if det else None
    T = cfg["window_T"]
    buf = WindowBuffer(T)
    dc, sc = cfg["data"], cfg["shield"]
    log = RunLogger(out_dir, P2_STEP_FIELDS if steplog else None, P2_EPISODE_FIELDS)
    t_wall = time.time()
    for ep in ep_ids:
        if replay is None:
            map_id, goal = arena.begin_episode(seed, ep, pool)
        else:
            map_id, goal = arena.begin_phase1_episode(seed, ep, replay[ep])
        eps = dc["eps_levels"][ep % len(dc["eps_levels"])] if eps_spec == "levels" else float(eps_spec)
        nrng = np.random.default_rng([seed, ep, 7])
        policy.reset()
        buf.reset()
        if shield:
            shield.reset()
        gt = arena.gt_pose()
        sectors = arena.sectors()
        d_prev = d0 = math.hypot(goal[0] - gt[0], goal[1] - gt[1])
        prev_a, ret, path, min_clear, outcome = 2, 0.0, 0.0, math.inf, "timeout"
        inj_left, inj_turn = 0, 0
        n_on, n_fp, n_shield_steps, trig_hist, t_contact = 0, 0, 0, [], None
        t_start = arena.sup.getTime()
        for step in range(cfg["max_steps"]):
            obs = build_observation(sectors, arena.odom, goal, prev_a, cfg)
            a = policy.act(obs)
            noisy = eps > 0 and nrng.random() < eps
            if noisy:
                a = int(nrng.integers(len(cfg["angular_speeds"])))
            v_p, w_p = action_to_cmd(a, cfg)
            v, w, injected, info = v_p, w_p, 0, None
            if inject and inj_left == 0 and nrng.random() < dc["recovery_inject_prob"]:
                lo, hi = dc["recovery_inject_steps"]
                inj_left, inj_turn = int(nrng.integers(lo, hi + 1)), recovery_turn(sectors)
            if inj_left > 0:
                v, w, injected = 0.0, inj_turn * sc["recovery_w"], 1
                inj_left -= 1
            elif shield:
                win = buf.window(window_row(sectors, v_p, w_p, cfg))
                v, w, info = shield.filter(win, sectors, v_p, w_p)
                if monitor:
                    v, w = v_p, w_p
                    info["active"] = info["onset"] = False
                trig_hist.append(info["triggered"])
                if info["onset"]:
                    n_on += 1
                    fp = not would_collide(gt, v_p, w_p, arena.layout, arena.dyn_positions, arena.dyn_time(),
                                           cfg, sc["fp_oracle_steps"])
                    n_fp += int(fp)
                n_shield_steps += int(info["active"])
            res = step_env(arena, v, w, goal, d_prev, gt)
            if res is None:
                outcome = "sim_error"
                break
            buf.push(window_row(sectors, v, w, cfg))
            ret += res["r"]
            path += res["ds"]
            min_clear = min(min_clear, res["clear"])
            done = res["collided"] or res["reached"] or step == cfg["max_steps"] - 1
            if steplog:
                gd, ga = goal_polar(arena.odom, goal)
                row = {"episode": ep, "step": step, "t": round(arena.sup.getTime() - t_start, 3),
                       "sim_t": round(arena.sup.getTime(), 3), "map_id": map_id, "eps": eps,
                       "goal_dist": round(gd, 4), "goal_angle": round(ga, 4), "prev_action": prev_a,
                       "action": a, "noisy": int(noisy), "injected": injected, "v_prop": v_p, "w_prop": w_p,
                       "v_cmd": v, "w_cmd": w, "shield_active": int(bool(info and info["active"])),
                       "shield_onset": int(bool(info and info["onset"])),
                       "risk": round(info["score"], 4) if info else "", "reward": round(res["r"], 4),
                       "min_range": round(float(sectors.min()), 4), "clearance": round(res["clear"], 4),
                       "odom_x": round(arena.odom[0], 4), "odom_y": round(arena.odom[1], 4),
                       "odom_th": round(arena.odom[2], 4), "gt_x": round(res["gt"][0], 4),
                       "gt_y": round(res["gt"][1], 4), "gt_th": round(res["gt"][2], 4),
                       "goal_x": round(goal[0], 3), "goal_y": round(goal[1], 3),
                       "collision": int(res["collided"]), "done": int(done)}
                for i in range(16):
                    row[f"lidar_{i:02d}"] = round(float(sectors[i]), 4)
                log.step(row)
            sectors, gt, d_prev, prev_a = res["sectors"], res["gt"], res["d_now"], a
            if res["collided"]:
                outcome, t_contact = "collision", arena.sup.getTime() - t_start
                break
            if res["reached"]:
                outcome = "goal"
                break
        lead, warned = "", ""
        if shield and outcome == "collision" and trig_hist:
            lt, wd = lead_time_s(trig_hist, len(trig_hist) - 1, t_contact)
            lead, warned = round(lt, 3), int(wd)
        log.episode({"episode": ep, "policy": pol_spec.split(":")[0], "seed": seed, "map_id": map_id,
                     "eps": eps, "shield": shield_spec.split(":")[0] if shield else "none",
                     "shield_param": (shield_spec.rsplit(":", 1)[-1] if shield else ""),
                     "steps": step + 1, "outcome": outcome, "return": round(ret, 3),
                     "sim_time_s": round(arena.sup.getTime() - t_start, 2), "path_length_m": round(path, 3),
                     "start_goal_dist_m": round(d0, 3), "min_clearance_m": round(min_clear, 4),
                     "final_goal_dist_m": round(d_prev, 3), "interventions": n_on, "fp_interventions": n_fp,
                     "shield_steps": n_shield_steps, "warned": warned, "lead_time_s": lead})
        print(f"[{pol_spec[:20]} {shield_spec[-24:]}] ep {ep:4d} map {map_id:2d}: {outcome:9s} steps {step + 1:3d} "
              f"int {n_on:2d} (wall {time.time() - t_wall:6.1f} s)", flush=True)
    log.close()


if __name__ == "__main__":
    arena = Arena()
    mode = os.environ.get("NAVSHIELD_MODE", "episodes")
    out = os.environ.get("NAVSHIELD_OUT", os.path.join(ROOT, "results", "p2_" + mode))
    if mode == "train_dqn":
        train_dqn(arena, int(os.environ.get("NAVSHIELD_SEED", "0")), out)
    else:
        run_episodes(arena, out)
    arena.sup.simulationQuit(0)
