"""Resume de avaliação a partir de episodes.csv + metrics_data.npz."""

from __future__ import annotations

import csv
import shutil
from pathlib import Path

import pytest

from food_delivery_gym.main.eval.eval_parallel import (
    derive_episode_seeds,
    create_eval_environment,
)
from food_delivery_gym.main.eval.experiment import eval_run_complete
from food_delivery_gym.main.optimizer import catalog as optimizer_catalog
from food_delivery_gym.main.statistics.simulation_stats import (
    load_eval_checkpoint,
    write_eval_checkpoint,
)
from food_delivery_gym.test.conftest import TINY


SEED = 42
OBJECTIVE = 3
NUM_RUNS = 2
TINY_PATH = str(TINY.resolve())


def _run(out: Path, num_workers: int = 1):
    env = create_eval_environment(
        OBJECTIVE, "tiny_scenario", scenario_path=TINY_PATH
    )
    optimizer = optimizer_catalog.build("nearest_driver", env, OBJECTIVE)
    from food_delivery_gym.main.eval.eval_parallel import EvalJobSpec

    eval_spec = None
    if num_workers > 1:
        eval_spec = EvalJobSpec(
            scenario="tiny_scenario",
            objective=OBJECTIVE,
            optimizer_key="nearest_driver",
            scenario_path=TINY_PATH,
        )
    return optimizer.run_simulations(
        NUM_RUNS,
        str(out) + "/",
        seed=SEED,
        save_individual_plots=False,
        save_mean_plots=False,
        num_workers=num_workers,
        eval_spec=eval_spec,
    )


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _ep_key(row: dict) -> tuple:
    return (
        int(row["seed"]),
        float(row["reward"]),
        int(float(row["length"])),
        float(row["distance"]) if row["distance"] not in (None, "") else None,
    )


def _drop_episode_from_checkpoint(dir_path: Path, episode_1based: int) -> None:
    seeds = derive_episode_seeds(SEED, NUM_RUNS)
    completed = load_eval_checkpoint(str(dir_path), seeds)
    idx = episode_1based - 1
    assert idx in completed
    del completed[idx]
    write_eval_checkpoint(str(dir_path), completed, hyperparameters={})
    summary = dir_path / "summary.json"
    if summary.is_file():
        summary.unlink()


def test_resume_matches_continuous_and_keeps_eval_seconds(tmp_path: Path):
    continuous = tmp_path / "continuous"
    continuous.mkdir()
    stats_full = _run(continuous)
    rows_full = _read_csv(continuous / "episodes.csv")
    assert len(rows_full) == NUM_RUNS
    eval_ep1 = rows_full[0]["eval_seconds"]
    key_ep1 = _ep_key(rows_full[0])
    key_ep2 = _ep_key(rows_full[1])

    resumed = tmp_path / "resumed"
    # Copia checkpoint completo e remove o episódio 2.
    shutil.copytree(continuous, resumed)
    _drop_episode_from_checkpoint(resumed, episode_1based=2)
    assert not eval_run_complete(resumed, NUM_RUNS, SEED)

    stats_resume = _run(resumed)
    rows_resume = _read_csv(resumed / "episodes.csv")
    assert len(rows_resume) == NUM_RUNS
    assert rows_resume[0]["eval_seconds"] == eval_ep1
    assert _ep_key(rows_resume[0]) == key_ep1
    assert _ep_key(rows_resume[1]) == key_ep2
    assert len(stats_resume._raw_episodes) == NUM_RUNS
    assert len(stats_full._raw_episodes) == NUM_RUNS
    assert (resumed / "summary.json").is_file()
    assert eval_run_complete(resumed, NUM_RUNS, SEED)


def test_seed_mismatch_aborts(tmp_path: Path):
    out = tmp_path / "seed_bad"
    out.mkdir()
    _run(out)
    rows = _read_csv(out / "episodes.csv")
    rows[0]["seed"] = str(int(rows[0]["seed"]) + 1)
    with (out / "episodes.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (out / "summary.json").unlink(missing_ok=True)

    with pytest.raises(ValueError, match="seed do episódio"):
        _run(out)


def test_csv_only_row_is_rerun(tmp_path: Path):
    continuous = tmp_path / "cont"
    continuous.mkdir()
    _run(continuous)
    rows_full = _read_csv(continuous / "episodes.csv")
    expected_reward_2 = rows_full[1]["reward"]

    partial = tmp_path / "partial"
    shutil.copytree(continuous, partial)
    seeds = derive_episode_seeds(SEED, NUM_RUNS)
    completed = load_eval_checkpoint(str(partial), seeds)
    # npz só com episódio 1; csv mantém as duas linhas.
    only_first = {0: completed[0]}
    write_eval_checkpoint(str(partial), only_first, hyperparameters={})
    with (partial / "episodes.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows_full[0].keys()))
        writer.writeheader()
        writer.writerows(rows_full)
    (partial / "summary.json").unlink(missing_ok=True)

    # Interseção = só episódio 1 → episódio 2 roda de novo.
    _run(partial)
    rows = _read_csv(partial / "episodes.csv")
    assert rows[1]["reward"] == expected_reward_2
    assert rows[1]["seed"] == rows_full[1]["seed"]


def test_derive_episode_seeds_prefix_stable():
    a = derive_episode_seeds(SEED, 2)
    b = derive_episode_seeds(SEED, 5)
    assert a == b[:2]
