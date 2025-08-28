from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch
from torch import nn


def _get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():  # for Apple Silicon
        return torch.device("mps")
    return torch.device("cpu")


class LSTMRegressor(nn.Module):
    def __init__(self, num_features: int, num_targets: int, hidden_size: int = 64, num_layers: int = 1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=num_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, num_targets),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        return self.head(last)


@dataclass
class TrainConfig:
    epochs: int = 10
    lr: float = 1e-3
    weight_decay: float = 1e-5
    batch_size: int = 128
    val_ratio: float = 0.1


def _train_val_split(X: np.ndarray, y: np.ndarray, val_ratio: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = X.shape[0]
    n_val = max(1, int(n * val_ratio)) if n > 10 else 1
    X_train, y_train = X[:-n_val], y[:-n_val]
    X_val, y_val = X[-n_val:], y[-n_val:]
    return X_train, y_train, X_val, y_val


def train_lstm_and_predict(X: np.ndarray, y: np.ndarray, epochs: int = 10) -> np.ndarray:
    """训练一个简易LSTM并返回最后一个样本的未来收益预测。

    返回: [num_horizons] 的向量
    """
    assert X.ndim == 3 and y.ndim == 2 and X.shape[0] == y.shape[0], "X/y 维度不匹配"
    if X.shape[0] < 8:  # 数据过少时退化为零预测
        return np.zeros((y.shape[1],), dtype=float)

    cfg = TrainConfig(epochs=epochs)
    device = _get_device()

    X_train, y_train, X_val, y_val = _train_val_split(X, y, cfg.val_ratio)
    num_features = X.shape[2]
    num_targets = y.shape[1]

    model = LSTMRegressor(num_features=num_features, num_targets=num_targets)
    model.to(device)
    optim = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = nn.MSELoss()

    def to_tensor(a: np.ndarray) -> torch.Tensor:
        return torch.tensor(a, dtype=torch.float32, device=device)

    X_train_t = to_tensor(X_train)
    y_train_t = to_tensor(y_train)
    X_val_t = to_tensor(X_val)
    y_val_t = to_tensor(y_val)

    model.train()
    for epoch in range(cfg.epochs):
        # 小批量训练（简单实现：整批或固定批）
        perm = torch.randperm(X_train_t.shape[0], device=device)
        for i in range(0, X_train_t.shape[0], cfg.batch_size):
            idx = perm[i : i + cfg.batch_size]
            xb = X_train_t[idx]
            yb = y_train_t[idx]

            optim.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optim.step()

        # 可选：简单的验证（不早停）
        model.eval()
        with torch.no_grad():
            _ = loss_fn(model(X_val_t), y_val_t)
        model.train()

    # 使用最后一个样本进行预测
    model.eval()
    with torch.no_grad():
        last_x = to_tensor(X[-1:])
        pred = model(last_x).squeeze(0).detach().cpu().numpy()
    return pred


