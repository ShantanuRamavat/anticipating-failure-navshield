"""Week 4: train the Stage-2 collision predictors on map-split data (TA feedback 1).

For every architecture (cnn T=10, lstm T=10, mlp T=1 ablation), horizon k and seed:
weighted BCE (pos_weight = sqrt(neg/pos)), AdamW, left-right mirror augmentation, model selection on validation-map AP.
Test-map scores are saved for the offline analysis (scripts/eval_predictor.py).

  python scripts/train_predictor.py --tag dqn [--archs cnn lstm mlp] [--seeds 0 1 2]
Output: results/p2/predictor/<tag>/{<arch>_k<k>_s<seed>.pt, scores/<split>__<model>.npy, logs/<model>.json}
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from navshield import load_config  # noqa: E402
from navshield.dataset import build_split  # noqa: E402
from navshield.predictor import make_model, save_model  # noqa: E402

ARCH_T = {"cnn": None, "lstm": None, "mlp": 1}       # None -> cfg window_T


def get_split(tag, split, cfg):
    root = os.path.join(ROOT, "results", "p2", "data", tag)
    cache = os.path.join(root, f"cache_{split}.npz")
    if os.path.isfile(cache):
        return dict(np.load(cache))
    d, _ = build_split(root, split, cfg)
    np.savez(cache, **d)
    return d


def predict(model, rows, idx, T, dev, bs=8192):
    model.eval()
    out = []
    with torch.no_grad():
        for b in range(0, len(idx), bs):
            x = rows[idx[b:b + bs, -T:]]
            out.append(torch.sigmoid(model(x)).float().cpu().numpy())
    return np.concatenate(out)


def train_one(arch, ki, seed, data, cfg, dev, log):
    pc = cfg["predictor"]
    T = ARCH_T[arch] or cfg["window_T"]
    k = cfg["horizons_k"][ki]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, va = data["train"], data["val"]
    rows_tr, idx_tr = torch.from_numpy(tr["rows"]).to(dev), torch.from_numpy(tr["idx"]).to(dev)
    # left-right mirror (sector i <-> sector (16 - i) mod 16, w -> -w): the task is mirror-symmetric
    mirror = [(16 - i) % 16 for i in range(16)] + [16, 17]
    rows_m = rows_tr[:, mirror].clone()
    rows_m[:, 17] = -rows_m[:, 17]
    y_tr = torch.from_numpy(tr["y"][:, ki]).to(dev)
    rows_va, idx_va = torch.from_numpy(va["rows"]).to(dev), torch.from_numpy(va["idx"]).to(dev)
    pos = float(tr["y"][:, ki].sum())
    pw = float(np.sqrt((len(y_tr) - pos) / max(pos, 1.0)))
    model = make_model(arch, T, pc).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=pc["lr"], weight_decay=pc["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, pc["epochs"])
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, device=dev))
    best, best_state, hist = -1.0, None, []
    n = len(y_tr)
    for ep in range(pc["epochs"]):
        model.train()
        perm = torch.from_numpy(rng.permutation(n)).to(dev)
        tot = 0.0
        for b in range(0, n, pc["batch"]):
            bi = perm[b:b + pc["batch"]]
            x = rows_tr[idx_tr[bi, -T:]]
            if pc.get("augment_mirror", False):
                flip = torch.rand(len(bi), device=dev) < 0.5
                x = torch.where(flip[:, None, None], rows_m[idx_tr[bi, -T:]], x)
            loss = lossf(model(x), y_tr[bi])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(bi)
        sched.step()
        ap = average_precision_score(va["y"][:, ki], predict(model, rows_va, idx_va, T, dev))
        hist.append((ep, tot / n, ap))
        if ap > best:
            best, best_state = ap, {kk: v.detach().cpu().clone() for kk, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    log.append({"arch": arch, "k": k, "seed": seed, "T": T, "pos_weight": pw, "train_pos": int(pos),
                "train_n": n, "best_val_ap": best, "history": hist})
    return model.cpu(), T, k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--archs", nargs="+", default=["cnn", "lstm", "mlp"])
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--ks", nargs="+", type=int, default=None)
    ap.add_argument("--skip-existing", action="store_true", help="skip models whose .pt and test scores exist (resume)")
    a = ap.parse_args()
    cfg = load_config()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data = {s: get_split(a.tag, s, cfg) for s in ("train", "val", "test")}
    for s, d in data.items():
        print(f"{s}: {len(d['y'])} windows, {len(np.unique(d['uid']))} episodes, maps "
              f"{d['map_id'].min()}-{d['map_id'].max()}, positives per k {d['y'].sum(0).astype(int).tolist()}")
    out = os.path.join(ROOT, "results", "p2", "predictor", a.tag)
    os.makedirs(out, exist_ok=True)
    seeds = a.seeds or cfg["predictor"]["seeds"]
    ks = a.ks or cfg["horizons_k"]
    log = []
    t0 = time.time()
    os.makedirs(os.path.join(out, "scores"), exist_ok=True)
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    for arch in a.archs:
        for k in ks:
            ki = cfg["horizons_k"].index(k)
            for seed in seeds:
                name = f"{arch}_k{k}_s{seed}"
                if a.skip_existing and os.path.isfile(os.path.join(out, name + ".pt")) and                         os.path.isfile(os.path.join(out, "scores", f"test__{name}.npy")):
                    print(f"{name}: exists, skipped", flush=True)
                    continue
                model, T, k = train_one(arch, ki, seed, data, cfg, dev, log)
                save_model(os.path.join(out, name + ".pt"), model,
                           {"arch": arch, "T": T, "k": k, "seed": seed, "pc": cfg["predictor"], "data_tag": a.tag})
                for s in ("val", "test"):   # one file per model, so several trainers can run in parallel
                    d = data[s]
                    np.save(os.path.join(out, "scores", f"{s}__{name}.npy"),
                            predict(model, torch.from_numpy(d["rows"]), torch.from_numpy(d["idx"]), T, "cpu"))
                json.dump(log[-1], open(os.path.join(out, "logs", name + ".json"), "w"), indent=1)
                print(f"{name}: val AP {log[-1]['best_val_ap']:.3f}  ({time.time() - t0:.0f}s)", flush=True)


def load_scores(pdir, split):
    """{model name: scores} for every model trained under results/p2/predictor/<tag>/."""
    import glob
    return {os.path.basename(f)[len(split) + 2:-4]: np.load(f)
            for f in glob.glob(os.path.join(pdir, "scores", f"{split}__*.npy"))}


if __name__ == "__main__":
    main()
