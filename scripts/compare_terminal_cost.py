import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from food_delivery_gym.main.environment.food_delivery_gym_env import FoodDeliveryGymEnv
from food_delivery_gym.main.optimizer import catalog
from food_delivery_gym.main.optimizer.terminal_cost.linear_model import DEFAULT_ROOT, samples_path
from food_delivery_gym.main.optimizer.terminal_cost.nn_train import episode_split
from food_delivery_gym.main.scenarios import get_all_scenarios
from scripts.collect_terminal_cost import expand_variants

ALL_SCENARIOS = get_all_scenarios()
MODELS = ("linear", "mlp")
HOLDOUT_FILES = {
    "linear": "linear_holdout.json",
    "mlp": "mlp_holdout.json",
}
FIELDNAMES = [
    "scenario",
    "objective",
    "base",
    "n_train",
    "n_test",
    "y_mean_holdout",
    "y_std_holdout",
    "linear_r2_holdout",
    "linear_mse_holdout",
    "linear_rmse_holdout",
    "mlp_r2_holdout",
    "mlp_mse_holdout",
    "mlp_rmse_holdout",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Monta a tabela de R², MSE e RMSE no holdout do linear e da MLP, "
            "com média e desvio do alvo no mesmo corte (não treina)."
        ),
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--input-dir",
        default=str(DEFAULT_ROOT),
        help=f"Diretório raiz com holdouts. Padrão: {DEFAULT_ROOT}.",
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


def discover_variants(root: Path) -> list[tuple[str, int, str]]:
    found: set[tuple[str, int, str]] = set()
    for filename in HOLDOUT_FILES.values():
        for path in sorted(root.rglob(filename)):
            try:
                relative = path.relative_to(root)
            except ValueError:
                continue
            if len(relative.parts) != 4:
                continue
            scenario, obj_dir, base_key, _ = relative.parts
            if not obj_dir.startswith("obj_"):
                continue
            try:
                objective = int(obj_dir.removeprefix("obj_"))
            except ValueError:
                continue
            found.add((scenario, objective, base_key))
    return sorted(found)


def load_holdout(root: Path, scenario: str, objective: int, base_key: str, model: str) -> dict:
    path = root / scenario / f"obj_{objective}" / base_key / HOLDOUT_FILES[model]
    empty = {"n_train": "", "n_test": "", "r2": "", "mse": "", "rmse": ""}
    if not path.is_file():
        return empty
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    mse = data.get("mse")
    return {
        "n_train": data.get("n_train", ""),
        "n_test": data.get("n_test", ""),
        "r2": "" if data.get("r2") is None else data["r2"],
        "mse": "" if mse is None else mse,
        "rmse": "" if mse is None else math.sqrt(float(mse)),
    }


def holdout_target(root: Path, scenario: str, objective: int, base_key: str) -> tuple[str, str]:
    """Média e desvio do retorno no mesmo corte de episódios do holdout."""
    path = samples_path(scenario, objective, base_key, root)
    if not path.is_file():
        return "", ""
    with np.load(path) as data:
        returns = np.asarray(data["returns"], dtype=np.float64)
        episode_id = np.asarray(data["episode_id"])
    split = episode_split(episode_id)
    if not split.test_mask.any():
        return "", ""
    target = returns[split.test_mask]
    return float(target.mean()), float(target.std())


def _cell(value, spec: str) -> str:
    if value == "" or value is None:
        return ""
    return format(float(value), spec)


def main():
    args = parse_args()
    root = Path(args.input_dir)
    if not root.is_dir():
        raise SystemExit(f"Diretório não encontrado: {root}")

    base_keys = None
    if args.bases is not None or args.cost_functions is not None:
        base_keys = {key for _, _, key in expand_variants(args.bases, args.cost_functions)}

    variants = discover_variants(root)
    if args.scenarios is not None:
        variants = [v for v in variants if v[0] in args.scenarios]
    if args.objectives is not None:
        variants = [v for v in variants if v[1] in args.objectives]
    if base_keys is not None:
        variants = [v for v in variants if v[2] in base_keys]

    if not variants:
        raise SystemExit(f"Nenhum holdout encontrado em {root}")

    rows = []
    for scenario, objective, base_key in variants:
        metrics = {
            model: load_holdout(root, scenario, objective, base_key, model)
            for model in MODELS
        }
        n_train = next((m["n_train"] for m in metrics.values() if m["n_train"] != ""), "")
        n_test = next((m["n_test"] for m in metrics.values() if m["n_test"] != ""), "")
        y_mean, y_std = holdout_target(root, scenario, objective, base_key)
        row = {
            "scenario": scenario,
            "objective": objective,
            "base": base_key,
            "n_train": n_train,
            "n_test": n_test,
            "y_mean_holdout": y_mean,
            "y_std_holdout": y_std,
        }
        for model in MODELS:
            row[f"{model}_r2_holdout"] = metrics[model]["r2"]
            row[f"{model}_mse_holdout"] = metrics[model]["mse"]
            row[f"{model}_rmse_holdout"] = metrics[model]["rmse"]
        rows.append(row)

    out_csv = root / "comparison.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    header = (
        f"{'scenario':8} {'obj':>3} {'base':28} {'n_test':>7} "
        f"{'y_mean':>10} {'y_std':>10} "
        f"{'lin_R2':>8} {'lin_RMSE':>10} {'mlp_R2':>8} {'mlp_RMSE':>10}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['scenario']:8} {row['objective']:>3} {row['base']:28} "
            f"{str(row['n_test']):>7} "
            f"{_cell(row['y_mean_holdout'], '.1f'):>10} {_cell(row['y_std_holdout'], '.1f'):>10} "
            f"{_cell(row['linear_r2_holdout'], '.4f'):>8} {_cell(row['linear_rmse_holdout'], '.1f'):>10} "
            f"{_cell(row['mlp_r2_holdout'], '.4f'):>8} {_cell(row['mlp_rmse_holdout'], '.1f'):>10}"
        )
    print(f"\n-> {out_csv}")
    print("R², MSE e RMSE são do holdout por episódio. y_mean/y_std são o retorno nesse corte.")


if __name__ == "__main__":
    main()
