import argparse
import time
from pathlib import Path

import numpy as np

from food_delivery_gym.main.environment.food_delivery_gym_env import FoodDeliveryGymEnv
from food_delivery_gym.main.optimizer import catalog
from food_delivery_gym.main.optimizer.terminal_cost.holdout import write_holdout_json
from food_delivery_gym.main.optimizer.terminal_cost.linear_model import DEFAULT_ROOT
from food_delivery_gym.main.optimizer.terminal_cost.mlp_model import (
    fit_mlp_full,
    fit_mlp_model,
    mlp_holdout_path,
    mlp_model_path,
)
from food_delivery_gym.main.optimizer.terminal_cost.nn_train import HOLDOUT_SEED
from food_delivery_gym.main.scenarios import get_all_scenarios
from scripts.collect_terminal_cost import expand_variants
from scripts.fit_terminal_cost_linear import discover_samples

ALL_SCENARIOS = get_all_scenarios()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Ajusta a MLP do custo terminal a partir de samples.npz.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--input-dir",
        default=str(DEFAULT_ROOT),
        help=f"Diretório raiz com samples.npz. Padrão: {DEFAULT_ROOT}.",
    )
    parser.add_argument(
        "--scenarios", "-s",
        nargs="+",
        choices=ALL_SCENARIOS,
        default=None,
        metavar="SCENARIO",
        help=f"Filtra cenários. Opções: {ALL_SCENARIOS}. Padrão: todos encontrados.",
    )
    parser.add_argument(
        "--objectives", "-o",
        nargs="+",
        type=int,
        choices=FoodDeliveryGymEnv.REWARD_OBJECTIVES,
        default=None,
        metavar="N",
        help="Filtra objetivos. Padrão: todos encontrados.",
    )
    parser.add_argument(
        "--bases", "-b",
        nargs="+",
        choices=catalog.cli_choices(rollout_base=True),
        default=None,
        metavar="BASE",
        help=(
            "Filtra políticas de base.\n"
            f"Opções: {catalog.cli_choices(rollout_base=True)}. Padrão: todas encontradas.\n"
            "'lowest' expande nas cost functions de --cost-functions."
        ),
    )
    parser.add_argument(
        "--cost-functions", "-c",
        nargs="+",
        choices=catalog.COST_FUNCTION_CHOICES,
        default=None,
        metavar="COST",
        help=(
            "Cost functions usadas quando a base é lowest.\n"
            f"Opções: {list(catalog.COST_FUNCTION_CHOICES)}. Padrão: todas."
        ),
    )
    return parser.parse_args()


def fit_one(samples_file: Path, scenario: str, objective: int, base_key: str, root: Path):
    with np.load(samples_file) as data:
        features = np.asarray(data["features"], dtype=np.float64)
        returns = np.asarray(data["returns"], dtype=np.float64)
        episode_id = np.asarray(data["episode_id"])
        alpha = float(data["alpha"])

    _, metrics = fit_mlp_model(
        features, returns, episode_id, alpha=alpha, seed=HOLDOUT_SEED
    )
    write_holdout_json(
        mlp_holdout_path(scenario, objective, base_key, root),
        scenario=scenario,
        objective=objective,
        base_key=base_key,
        model="mlp",
        n_train=metrics["n_train"],
        n_test=metrics["n_test"],
        r2=metrics["r2"],
        mse=metrics["mse"],
        alpha=alpha,
    )

    model = fit_mlp_full(features, returns, episode_id, alpha=alpha, seed=HOLDOUT_SEED)
    out_model = mlp_model_path(scenario, objective, base_key, root)
    model.save(out_model, scenario=scenario, objective=objective, base_key=base_key)
    return out_model, len(returns), metrics["r2"]


def main():
    args = parse_args()
    root = Path(args.input_dir)
    if not root.is_dir():
        raise SystemExit(f"Diretório não encontrado: {root}")

    base_keys = None
    if args.bases is not None or args.cost_functions is not None:
        base_keys = {key for _, _, key in expand_variants(args.bases, args.cost_functions)}

    samples = discover_samples(root, args.scenarios, args.objectives, base_keys)
    if not samples:
        raise SystemExit(f"Nenhum samples.npz encontrado em {root}")

    print(f"Ajustando MLP em {len(samples)} variante(s) em {root}\n")
    for samples_file, scenario, objective, base_key in samples:
        start = time.perf_counter()
        out_model, n, holdout_r2 = fit_one(samples_file, scenario, objective, base_key, root)
        elapsed = time.perf_counter() - start
        holdout_str = "n/a" if holdout_r2 is None else f"{holdout_r2:.4f}"
        print(
            f"[{scenario} | obj {objective} | {base_key}] "
            f"{n} amostras, R²_holdout={holdout_str}, {elapsed:.1f}s -> {out_model}"
        )


if __name__ == "__main__":
    main()
