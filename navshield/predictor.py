"""Stage 2: supervised collision predictors (proposal Section 7).

Input: a T x 18 window (16 lidar sectors / 3.5 m, v / 0.15, w / 1.5), oldest row first,
newest row = the command about to be executed. Output: logit of P(collision within k steps).

  cnn   1D-CNN along time (main model)
  lstm  single-layer LSTM (variant)
  mlp   T = 1 ablation (B3): the current row only, no temporal information
"""
import numpy as np
import torch
import torch.nn as nn

N_FEAT = 18


class CNN1D(nn.Module):
    def __init__(self, T, ch=64, dropout=0.1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(N_FEAT, ch, 3, padding=1), nn.ReLU(),
            nn.Conv1d(ch, ch, 3, padding=1), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(ch * T, 64), nn.ReLU(),
                                  nn.Linear(64, 1))

    def forward(self, x):                      # x: (B, T, 18)
        return self.head(self.conv(x.transpose(1, 2))).squeeze(1)


class LSTMNet(nn.Module):
    def __init__(self, T, hidden=64, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(N_FEAT, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden + N_FEAT, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(torch.cat([out[:, -1], x[:, -1]], 1)).squeeze(1)


class MLPNet(nn.Module):
    def __init__(self, T=1, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(N_FEAT * T, 128), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        return self.net(x.flatten(1)).squeeze(1)


def make_model(arch, T, pc):
    if arch == "cnn":
        return CNN1D(T, pc["cnn_channels"], pc["dropout"])
    if arch == "lstm":
        return LSTMNet(T, pc["lstm_hidden"], pc["dropout"])
    if arch == "mlp":
        return MLPNet(T, pc["dropout"])
    raise ValueError(arch)


def save_model(path, model, meta):
    torch.save({"state_dict": model.state_dict(), **meta}, path)


def load_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = make_model(ck["arch"], ck["T"], ck["pc"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck


def load_scorer(path):
    """Callable window (T_full x 18 numpy) -> probability. Uses the last ck['T'] rows, so a
    T = 1 model can be driven by the same 10-row buffer as the T = 10 models."""
    torch.set_num_threads(1)
    model, ck = load_model(path)
    T = ck["T"]

    def score(window):
        x = torch.from_numpy(np.ascontiguousarray(window[-T:], dtype=np.float32))[None]
        with torch.no_grad():
            return float(torch.sigmoid(model(x)).item())

    score.T, score.k, score.arch = T, ck["k"], ck["arch"]
    return score
