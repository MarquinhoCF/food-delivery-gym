from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from food_delivery_gym.main.optimizer.terminal_cost.features import FEATURE_NAMES
from food_delivery_gym.main.optimizer.terminal_cost.nn_train import (  # pyright: ignore[reportMissingImports]
    episode_split,
    make_feature_batches,
    mse,
    r_squared,
    split_train_val_masks,
    standardize_fit,
    train_regressor,
)

HIDDEN = 64


class _MlpNet(nn.Module):
    def __init__(self, in_dim: int = len(FEATURE_NAMES)):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, HIDDEN),
            nn.ReLU(),
            nn.Linear(HIDDEN, HIDDEN),
            nn.ReLU(),
            nn.Linear(HIDDEN, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def mlp_model_path(scenario: str, objective: int, base_key: str, root: Path | str | None = None) -> Path:
    from food_delivery_gym.main.optimizer.terminal_cost import linear_model as lm

    root = lm.DEFAULT_ROOT if root is None else root
    return Path(root) / scenario / f"obj_{objective}" / base_key / "mlp_model.npz"


def mlp_holdout_path(scenario: str, objective: int, base_key: str, root: Path | str | None = None) -> Path:
    from food_delivery_gym.main.optimizer.terminal_cost import linear_model as lm

    root = lm.DEFAULT_ROOT if root is None else root
    return Path(root) / scenario / f"obj_{objective}" / base_key / "mlp_holdout.json"


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def _forward_numpy(
    x: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
    w3: np.ndarray,
    b3: np.ndarray,
) -> np.ndarray:
    h = _relu(x @ w1.T + b1)
    h = _relu(h @ w2.T + b2)
    return (h @ w3.T + b3).reshape(-1)


@dataclass
class MlpTerminalCostModel:
    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: np.ndarray
    w3: np.ndarray
    b3: np.ndarray
    feature_mean: np.ndarray
    feature_std: np.ndarray
    target_mean: float
    target_std: float
    alpha: float

    @classmethod
    def from_torch(
        cls,
        net: _MlpNet,
        feature_mean: np.ndarray,
        feature_std: np.ndarray,
        target_mean: float,
        target_std: float,
        alpha: float,
    ) -> "MlpTerminalCostModel":
        layers = [m for m in net.net if isinstance(m, nn.Linear)]
        return cls(
            w1=layers[0].weight.detach().cpu().numpy().astype(np.float64),
            b1=layers[0].bias.detach().cpu().numpy().astype(np.float64),
            w2=layers[1].weight.detach().cpu().numpy().astype(np.float64),
            b2=layers[1].bias.detach().cpu().numpy().astype(np.float64),
            w3=layers[2].weight.detach().cpu().numpy().astype(np.float64),
            b3=layers[2].bias.detach().cpu().numpy().astype(np.float64),
            feature_mean=np.asarray(feature_mean, dtype=np.float64),
            feature_std=np.asarray(feature_std, dtype=np.float64),
            target_mean=float(target_mean),
            target_std=float(target_std),
            alpha=float(alpha),
        )

    @classmethod
    def load(cls, path: Path | str) -> "MlpTerminalCostModel":
        with np.load(path) as data:
            return cls(
                w1=np.asarray(data["w1"], dtype=np.float64),
                b1=np.asarray(data["b1"], dtype=np.float64),
                w2=np.asarray(data["w2"], dtype=np.float64),
                b2=np.asarray(data["b2"], dtype=np.float64),
                w3=np.asarray(data["w3"], dtype=np.float64),
                b3=np.asarray(data["b3"], dtype=np.float64),
                feature_mean=np.asarray(data["feature_mean"], dtype=np.float64),
                feature_std=np.asarray(data["feature_std"], dtype=np.float64),
                target_mean=float(data["target_mean"]),
                target_std=float(data["target_std"]),
                alpha=float(data["alpha"]),
            )

    def save(
        self,
        path: Path,
        *,
        scenario: str,
        objective: int,
        base_key: str,
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            w1=self.w1,
            b1=self.b1,
            w2=self.w2,
            b2=self.b2,
            w3=self.w3,
            b3=self.b3,
            feature_mean=self.feature_mean,
            feature_std=self.feature_std,
            target_mean=np.float64(self.target_mean),
            target_std=np.float64(self.target_std),
            feature_names=np.array(FEATURE_NAMES),
            alpha=np.float64(self.alpha),
            scenario=np.str_(scenario),
            objective=np.int64(objective),
            base_key=np.str_(base_key),
        )

    def predict_batch(self, features: np.ndarray) -> np.ndarray:
        x = (np.asarray(features, dtype=np.float64) - self.feature_mean) / self.feature_std
        z = _forward_numpy(x, self.w1, self.b1, self.w2, self.b2, self.w3, self.b3)
        return z * self.target_std + self.target_mean

    def predict(self, features: np.ndarray) -> float:
        return float(self.predict_batch(np.asarray(features, dtype=np.float64).reshape(1, -1))[0])


def fit_mlp_model(
    features: np.ndarray,
    returns: np.ndarray,
    episode_id: np.ndarray,
    *,
    alpha: float,
    seed: int = 0,
    train_mask: np.ndarray | None = None,
) -> tuple[MlpTerminalCostModel, dict]:
    """
    Ajusta a MLP. Se train_mask for None, usa o split padrão e reporta métricas
    no holdout; o modelo retornado é o treinado só no fit_mask (sem holdout).
    """
    features = np.asarray(features, dtype=np.float64)
    returns = np.asarray(returns, dtype=np.float64)
    episode_id = np.asarray(episode_id)

    split = episode_split(episode_id, seed=seed)
    if train_mask is None:
        train_mask = split.train_mask
        test_mask = split.test_mask
    else:
        train_mask = np.asarray(train_mask, dtype=bool)
        test_mask = ~train_mask

    fit_mask, val_mask = split_train_val_masks(episode_id, train_mask, seed)
    feature_mean, feature_std = standardize_fit(features[fit_mask])
    target_mean = float(returns[fit_mask].mean())
    target_std = float(returns[fit_mask].std())
    if target_std < 1e-8:
        target_std = 1.0

    x = (features - feature_mean) / feature_std
    y = (returns - target_mean) / target_std

    net = train_regressor(
        _MlpNet(in_dim=features.shape[1]),
        make_feature_batches(x, y, fit_mask),
        make_feature_batches(x, y, val_mask),
        seed=seed,
    )
    model = MlpTerminalCostModel.from_torch(
        net, feature_mean, feature_std, target_mean, target_std, alpha
    )

    metrics = {
        "n_train": int(train_mask.sum()),
        "n_test": int(test_mask.sum()),
        "r2": None,
        "mse": None,
    }
    if test_mask.any():
        pred = model.predict_batch(features[test_mask])
        metrics["r2"] = r_squared(returns[test_mask], pred)
        metrics["mse"] = mse(returns[test_mask], pred)
    return model, metrics


def fit_mlp_full(
    features: np.ndarray,
    returns: np.ndarray,
    episode_id: np.ndarray,
    *,
    alpha: float,
    seed: int = 0,
) -> MlpTerminalCostModel:
    """Ajuste em todas as linhas (artefato de produção)."""
    mask = np.ones(len(returns), dtype=bool)
    model, _ = fit_mlp_model(
        features, returns, episode_id, alpha=alpha, seed=seed, train_mask=mask
    )
    return model
