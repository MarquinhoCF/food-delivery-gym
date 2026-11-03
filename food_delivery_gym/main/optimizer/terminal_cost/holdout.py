from __future__ import annotations

import json
from pathlib import Path


def write_holdout_json(
    path: Path,
    *,
    scenario: str,
    objective: int,
    base_key: str,
    model: str,
    n_train: int,
    n_test: int,
    r2: float | None,
    mse: float | None,
    alpha: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "scenario": scenario,
        "objective": int(objective),
        "base_key": base_key,
        "model": model,
        "n_train": int(n_train),
        "n_test": int(n_test),
        "r2": None if r2 is None else float(r2),
        "mse": None if mse is None else float(mse),
        "alpha": float(alpha),
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
