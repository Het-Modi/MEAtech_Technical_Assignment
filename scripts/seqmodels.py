"""LSTM / Transformer forecasters for Task 4.
Input: last W cycles of retention and fade rate + the C-rate. Output: the next fade rate.
Forecasts are made recursively; an ensemble of seeds gives the spread.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
DELTA_SCALE = 100.0


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


class LSTMForecaster(nn.Module):
    def __init__(self, n_in: int = 3, hidden: int = 32, layers: int = 1, dropout: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 16), nn.Tanh(), nn.Linear(16, 1))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class TransformerForecaster(nn.Module):
    def __init__(self, n_in: int = 3, d_model: int = 32, nhead: int = 4, layers: int = 2,
                 window: int = 8, dropout: float = 0.1):
        super().__init__()
        self.inp = nn.Linear(n_in, d_model)
        self.pos = nn.Parameter(torch.zeros(1, window, d_model))
        enc = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=64, dropout=dropout,
                                         batch_first=True)
        self.enc = nn.TransformerEncoder(enc, num_layers=layers)
        self.head = nn.Sequential(nn.Linear(d_model, 16), nn.Tanh(), nn.Linear(16, 1))

    def forward(self, x):
        h = self.enc(self.inp(x) + self.pos[:, : x.shape[1]])
        return self.head(h[:, -1, :]).squeeze(-1)


def _features(r: np.ndarray, c_rate: float) -> np.ndarray:
    d = np.r_[0.0, np.diff(r)] * DELTA_SCALE
    return np.column_stack([r, d, np.full(len(r), c_rate / 3.0)])


def make_windows(trajectories: list[tuple[np.ndarray, float]], window: int):
    xs, ys = [], []
    for r, c in trajectories:
        f = _features(np.asarray(r, float), c)
        for t in range(window, len(r)):
            xs.append(f[t - window:t])
            ys.append((r[t] - r[t - 1]) * DELTA_SCALE)
    if not xs:
        return np.zeros((0, window, 3), np.float32), np.zeros(0, np.float32)
    return np.asarray(xs, np.float32), np.asarray(ys, np.float32)


def train(model: nn.Module, X: np.ndarray, y: np.ndarray, epochs: int = 300, lr: float = 3e-3,
          weight_decay: float = 1e-4, batch: int = 32, seed: int = 0) -> nn.Module:
    set_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
    n = len(Xt)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            loss = nn.functional.smooth_l1_loss(model(Xt[idx]), yt[idx], beta=0.5)
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return model


@torch.no_grad()
def recursive_forecast(model: nn.Module, history: np.ndarray, c_rate: float, steps: int,
                       window: int, floor: float = 0.0) -> np.ndarray:
    r = list(np.asarray(history, float))
    for _ in range(steps):
        f = _features(np.asarray(r[-(window + 1):]), c_rate)[-window:]
        d = float(model(torch.from_numpy(f[None].astype(np.float32)))) / DELTA_SCALE
        d = min(d, 0.0)  # capacity does not recover
        r.append(max(r[-1] + d, floor))
    return np.asarray(r[len(history):])


def ensemble_forecast(kind: str, train_traj: list[tuple[np.ndarray, float]], history: np.ndarray,
                      c_rate: float, steps: int, window: int = 8, n_models: int = 5,
                      epochs: int = 300, seed0: int = 0) -> np.ndarray:
    """Returns (n_models, steps) retention forecasts."""
    X, y = make_windows(train_traj, window)
    if len(X) < 8:
        raise ValueError("not enough training windows")
    preds = []
    for m in range(n_models):
        set_seed(seed0 + m)
        model = LSTMForecaster() if kind == "lstm" else TransformerForecaster(window=window)
        train(model, X, y, epochs=epochs, seed=seed0 + m)
        preds.append(recursive_forecast(model, history, c_rate, steps, window))
    return np.asarray(preds)
