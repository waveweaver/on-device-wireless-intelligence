"""Models for the three tasks. The MLP is the one deployed on-device (ONNX, int8, C++)."""

from __future__ import annotations

import numpy as np
import pandas as pd


class Standardizer:
    """Median imputation + standardisation, fitted on training rows only."""

    def fit(self, x: np.ndarray) -> Standardizer:
        self.median = np.nanmedian(x, axis=0)
        filled = np.where(np.isnan(x), self.median, x)
        self.mean = filled.mean(axis=0)
        self.std = filled.std(axis=0)
        self.std[self.std == 0] = 1.0
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return ((np.where(np.isnan(x), self.median, x) - self.mean) / self.std).astype(np.float32)


def mlp(n_in: int, n_out: int = 1, hidden: tuple[int, ...] = (64, 32)):
    import torch.nn as nn

    layers, prev = [], n_in
    for h in hidden:
        layers += [nn.Linear(prev, h), nn.ReLU()]
        prev = h
    layers.append(nn.Linear(prev, n_out))
    return nn.Sequential(*layers)


def train_mlp(x_tr, y_tr, x_va, y_va, task: str, epochs: int = 60, seed: int = 0,
              hidden=(64, 32)):
    """Adam, early stopping on validation loss. Regression targets are log1p(Mbps)."""
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    torch.set_num_threads(4)
    model = mlp(x_tr.shape[1], 1, hidden)
    loss_fn = nn.HuberLoss() if task == "regression" else nn.BCEWithLogitsLoss()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    xt, yt = torch.tensor(x_tr), torch.tensor(y_tr, dtype=torch.float32)[:, None]
    xv, yv = torch.tensor(x_va), torch.tensor(y_va, dtype=torch.float32)[:, None]
    best, best_state, patience = float("inf"), None, 0
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(xt), generator=g)
        for i in range(0, len(xt), 256):
            idx = perm[i:i + 256]
            opt.zero_grad()
            loss_fn(model(xt[idx]), yt[idx]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = loss_fn(model(xv), yv).item()
        if v < best - 1e-4:
            best, patience = v, 0
            best_state = {k: t.clone() for k, t in model.state_dict().items()}
        else:
            patience += 1
            if patience >= 8:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model


def predict_mlp(model, x: np.ndarray) -> np.ndarray:
    import torch

    with torch.no_grad():
        return model(torch.tensor(x)).numpy()[:, 0]


def hgb(task: str, seed: int = 0):
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

    if task == "regression":
        return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05,
                                             early_stopping=True, random_state=seed)
    return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05,
                                          early_stopping=True, random_state=seed)


def baselines(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Throughput estimators used by video players and transport stacks today."""
    return {"last value": df.dl_last.to_numpy(),
            "mean of last 10 s": df.dl_mean.to_numpy(),
            "harmonic mean of last 5 s": df.dl_hmean5.to_numpy()}
