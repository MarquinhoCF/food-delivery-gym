from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

_STD_FLOOR = 1e-8
HOLDOUT_FRACTION = 0.2
HOLDOUT_SEED = 0
VAL_FRACTION_OF_TRAIN = 0.1


@dataclass(frozen=True)
class EpisodeSplit:
    train_mask: np.ndarray
    test_mask: np.ndarray
    n_train: int
    n_test: int


def episode_split(episode_id: np.ndarray, *, seed: int = HOLDOUT_SEED, holdout: float = HOLDOUT_FRACTION) -> EpisodeSplit:
    """Separa linhas por episódio inteiro (80/20). Mesma semente -> mesmo holdout."""
    episode_id = np.asarray(episode_id)
    unique = np.unique(episode_id)
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    n_test_eps = max(1, int(round(len(unique) * holdout))) if len(unique) > 1 else 0
    test_eps = set(unique[:n_test_eps].tolist())
    test_mask = np.isin(episode_id, list(test_eps))
    train_mask = ~test_mask
    if not train_mask.any():
        train_mask = np.ones_like(test_mask, dtype=bool)
        test_mask = np.zeros_like(test_mask, dtype=bool)
    return EpisodeSplit(
        train_mask=train_mask,
        test_mask=test_mask,
        n_train=int(train_mask.sum()),
        n_test=int(test_mask.sum()),
    )


def standardize_fit(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std = np.where(std < _STD_FLOOR, 1.0, std)
    return mean.astype(np.float64), std.astype(np.float64)


def r_squared(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    residual = y_true - y_pred
    total = y_true - y_true.mean()
    return float(1.0 - (residual @ residual) / max((total @ total), 1e-12))


def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    return float(np.mean((y_true - y_pred) ** 2))


def _val_mask_from_train(episode_id: np.ndarray, train_mask: np.ndarray, seed: int) -> np.ndarray:
    train_eps = np.unique(episode_id[train_mask])
    if len(train_eps) < 2:
        return np.zeros_like(train_mask, dtype=bool)
    rng = np.random.default_rng(seed + 1)
    rng.shuffle(train_eps)
    n_val = max(1, int(round(len(train_eps) * VAL_FRACTION_OF_TRAIN)))
    val_eps = set(train_eps[:n_val].tolist())
    return train_mask & np.isin(episode_id, list(val_eps))


def train_regressor(
    model: nn.Module,
    train_batches: list[tuple[tuple[torch.Tensor, ...], torch.Tensor]],
    val_batches: list[tuple[tuple[torch.Tensor, ...], torch.Tensor]],
    *,
    max_epochs: int = 200,
    patience: int = 20,
    lr: float = 1e-3,
    seed: int = 0,
) -> nn.Module:
    """Adam + early stop no erro de validação (alvo já padronizado)."""
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_val = float("inf")
    stale = 0

    for _ in range(max_epochs):
        model.train()
        for inputs, target in train_batches:
            opt.zero_grad()
            pred = model(*[t.to(device) for t in inputs]).squeeze(-1)
            loss = loss_fn(pred, target.to(device))
            loss.backward()
            opt.step()

        model.eval()
        val_losses: list[float] = []
        with torch.no_grad():
            for inputs, target in val_batches or train_batches:
                pred = model(*[t.to(device) for t in inputs]).squeeze(-1)
                val_losses.append(float(loss_fn(pred, target.to(device)).item()))
        val = float(np.mean(val_losses)) if val_losses else 0.0
        if val + 1e-9 < best_val:
            best_val = val
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model


def make_feature_batches(
    x: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
    *,
    batch_size: int = 256,
) -> list[tuple[tuple[torch.Tensor, ...], torch.Tensor]]:
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return []
    batches = []
    for start in range(0, len(idx), batch_size):
        rows = idx[start : start + batch_size]
        batches.append(
            (
                (torch.as_tensor(x[rows], dtype=torch.float32),),
                torch.as_tensor(y[rows], dtype=torch.float32),
            )
        )
    return batches


def split_train_val_masks(episode_id: np.ndarray, train_mask: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    val_mask = _val_mask_from_train(episode_id, train_mask, seed)
    fit_mask = train_mask & ~val_mask
    if not fit_mask.any():
        fit_mask = train_mask
        val_mask = np.zeros_like(train_mask, dtype=bool)
    return fit_mask, val_mask
