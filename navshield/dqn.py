"""Stage 1: custom Deep Q-Network (proposal Section 5).

Double DQN with a soft-updated target network, uniform experience replay, Huber loss and
linear epsilon-greedy decay. Timeouts are treated as truncation (the target still
bootstraps); only goal and collision are terminal. Rewards are multiplied by
`reward_scale` inside the learner only, which leaves the optimal policy unchanged."""
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class QNet(nn.Module):
    def __init__(self, n_in=19, n_out=5, hidden=(256, 256)):
        super().__init__()
        layers, d = [], n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        layers.append(nn.Linear(d, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class Replay:
    def __init__(self, cap, n_obs, rng):
        self.cap, self.rng, self.n, self.i = cap, rng, 0, 0
        self.o = np.zeros((cap, n_obs), np.float32)
        self.o2 = np.zeros((cap, n_obs), np.float32)
        self.a = np.zeros(cap, np.int64)
        self.r = np.zeros(cap, np.float32)
        self.d = np.zeros(cap, np.float32)

    def add(self, o, a, r, o2, d):
        i = self.i
        self.o[i], self.a[i], self.r[i], self.o2[i], self.d[i] = o, a, r, o2, d
        self.i = (i + 1) % self.cap
        self.n = min(self.n + 1, self.cap)

    def sample(self, b):
        idx = self.rng.integers(0, self.n, b)
        return (torch.from_numpy(self.o[idx]), torch.from_numpy(self.a[idx]), torch.from_numpy(self.r[idx]),
                torch.from_numpy(self.o2[idx]), torch.from_numpy(self.d[idx]))


class DQNAgent:
    def __init__(self, cfg, seed=0, n_obs=19):
        self.c = dict(cfg["dqn"])
        self.n_actions = len(cfg["angular_speeds"])
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.q = QNet(n_obs, self.n_actions, tuple(self.c["hidden"]))
        self.tgt = copy.deepcopy(self.q)
        self.opt = torch.optim.Adam(self.q.parameters(), lr=self.c["lr"])
        self.buf = Replay(self.c["buffer"], n_obs, self.rng)
        self.steps, self.updates = 0, 0
        self.last_loss, self.last_q = float("nan"), float("nan")

    def epsilon(self):
        c = self.c
        f = min(1.0, self.steps / max(1, c["eps_decay_steps"]))
        return c["eps_start"] + f * (c["eps_end"] - c["eps_start"])

    def greedy(self, obs):
        with torch.no_grad():
            return int(self.q(torch.as_tensor(obs, dtype=torch.float32)[None]).argmax(1).item())

    def act(self, obs, eps):
        if self.rng.random() < eps:
            return int(self.rng.integers(self.n_actions))
        return self.greedy(obs)

    def observe(self, o, a, r, o2, terminal):
        self.buf.add(o, a, r * self.c["reward_scale"], o2, float(terminal))
        self.steps += 1
        if self.steps >= self.c["learning_starts"] and self.steps % self.c["train_every"] == 0:
            self.update()

    def update(self):
        c = self.c
        o, a, r, o2, d = self.buf.sample(c["batch"])
        with torch.no_grad():
            a2 = self.q(o2).argmax(1, keepdim=True)                     # double DQN: online net picks
            q2 = self.tgt(o2).gather(1, a2).squeeze(1)                  # target net scores
            if c.get("clipped_double", False):
                # clipped double Q (Fujimoto et al. 2018): min of the two estimates counters the
                # maximisation bias that made the plain double-DQN values drift upwards
                q2 = torch.minimum(q2, self.q(o2).gather(1, a2).squeeze(1))
            y = r + c["gamma"] * (1.0 - d) * q2
        q = self.q(o).gather(1, a[:, None]).squeeze(1)
        if c.get("loss", "huber") == "mse":
            loss = F.mse_loss(q, y)
        else:   # Huber; delta = 1 is the classic DQN setting
            loss = F.huber_loss(q, y, delta=c.get("huber_delta", 1.0))
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), c["grad_clip"])
        self.opt.step()
        with torch.no_grad():
            for p, pt in zip(self.q.parameters(), self.tgt.parameters()):
                pt.mul_(1.0 - c["target_tau"]).add_(c["target_tau"] * p)
        self.updates += 1
        self.last_loss, self.last_q = float(loss.item()), float(q.mean().item())

    def save(self, path, extra=None):
        torch.save({"state_dict": self.q.state_dict(), "hidden": self.c["hidden"], "steps": self.steps,
                    **(extra or {})}, path)


class DQNPolicy:
    """Greedy policy from a saved checkpoint; same interface as the Week-1 baselines."""
    name = "dqn"

    def __init__(self, path, n_actions=5):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.q = QNet(19, n_actions, tuple(ck["hidden"]))
        self.q.load_state_dict(ck["state_dict"])
        self.q.eval()

    def reset(self):
        pass

    def act(self, obs):
        with torch.no_grad():
            return int(self.q(torch.as_tensor(obs, dtype=torch.float32)[None]).argmax(1).item())
