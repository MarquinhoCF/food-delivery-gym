from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
from typing import Any

import optuna
from optuna.samplers import NSGAIISampler
from optuna.trial import TrialState

from food_delivery_gym.main.eval.eval_parallel import (
    EpisodeJob,
    EvalJobSpec,
    derive_episode_seeds,
    run_episode_job,
)
from food_delivery_gym.main.eval.silence import silence_eval_noise

# ---------------------------------------------------------------------------
# Espaço de busca (fixos fora: base/cost/alpha/terminal/expansion_order)
# ---------------------------------------------------------------------------

HORIZONS = (5, 10, 20, 30, 40)
ITERATIONS = (8, 16, 32, 64, 96)
EXPLORATION_WEIGHTS = (1.0, 2.0, 5.0, 10.0, 20.0)
DEPTHS = (2, 3, 4, 5)
MAX_OUTCOMES = (1, 2, 4, 8)
MAX_EXPANDED_ACTIONS = (2, 3, 4, 6, 8)

FIXED_BASE = "lowest"
FIXED_COST = "weighted_score"
FIXED_ALPHA = 0.9
FIXED_TERMINAL = "linear"
FIXED_EXPANSION_ORDER = "heuristic"

COLLAPSE_REWARD = -80_000.0

DEFAULT_SCENARIO = "medium"
DEFAULT_OBJECTIVE = 3
DEFAULT_SEED = 42
DEFAULT_NUM_EPISODES = 4
DEFAULT_N_TRIALS = 40
DEFAULT_WORKERS = 4
DEFAULT_STORAGE = "data/optuna/mcts_medium.db"
DEFAULT_STUDY_NAME = "mcts_medium"


def is_feasible(iterations: int, max_expanded_actions: int, max_outcomes: int) -> bool:
    return iterations >= max_expanded_actions * max_outcomes


def feasible_iterations(max_expanded_actions: int, max_outcomes: int) -> list[int]:
    """Valores de `iterations` do espaço que ainda enchem a raiz."""
    return [
        i
        for i in ITERATIONS
        if is_feasible(i, max_expanded_actions, max_outcomes)
    ]


def iterations_from_rank(iterations_rank: int, max_expanded_actions: int, max_outcomes: int) -> int:
    """
    Mapeia um rank fixo (0 .. len(ITERATIONS)-1) para um 'iterations' viável.

    Optuna não aceita CategoricalDistribution dinâmico; o rank tem domínio
    fixo e o valor efetivo é o índice no subconjunto viável (com clamp).
    """
    iters = feasible_iterations(max_expanded_actions, max_outcomes)
    if not iters:
        raise RuntimeError(
            "espaço sem iterations viáveis para "
            f"max_expanded_actions={max_expanded_actions} "
            f"max_outcomes={max_outcomes}"
        )
    rank = int(iterations_rank)
    if rank < 0:
        raise ValueError(f"iterations_rank deve ser >= 0; recebido {rank}")
    return iters[min(rank, len(iters) - 1)]


def rank_for_iterations(iterations: int, max_expanded_actions: int, max_outcomes: int) -> int:
    iters = feasible_iterations(max_expanded_actions, max_outcomes)
    try:
        return iters.index(int(iterations))
    except ValueError as exc:
        raise ValueError(
            f"iterations={iterations} inviável para "
            f"max_expanded_actions={max_expanded_actions} "
            f"max_outcomes={max_outcomes}"
        ) from exc


def suggest_mcts_params(trial: optuna.Trial) -> dict[str, Any]:
    """Sugere um ponto sempre viável."""
    horizon = trial.suggest_categorical("horizon", list(HORIZONS))
    exploration_weight = trial.suggest_categorical(
        "exploration_weight", list(EXPLORATION_WEIGHTS)
    )
    depth = trial.suggest_categorical("depth", list(DEPTHS))
    max_outcomes = trial.suggest_categorical("max_outcomes", list(MAX_OUTCOMES))
    max_expanded_actions = trial.suggest_categorical(
        "max_expanded_actions", list(MAX_EXPANDED_ACTIONS)
    )
    iterations_rank = trial.suggest_int(
        "iterations_rank", 0, len(ITERATIONS) - 1
    )
    iterations = iterations_from_rank(
        iterations_rank, max_expanded_actions, max_outcomes
    )
    return {
        "horizon": horizon,
        "iterations": iterations,
        "exploration_weight": exploration_weight,
        "depth": depth,
        "max_outcomes": max_outcomes,
        "max_expanded_actions": max_expanded_actions,
    }


def effective_params_from_trial(trial: optuna.trial.FrozenTrial) -> dict[str, Any]:
    raw = dict(trial.params)
    if "iterations_rank" in raw:
        rank = int(raw.pop("iterations_rank"))
        raw["iterations"] = iterations_from_rank(
            rank,
            int(raw["max_expanded_actions"]),
            int(raw["max_outcomes"]),
        )
    return raw


def knee_from_pareto(points: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Joelho da fronteira: maximiza reward_norm - time_norm após normalizar [0, 1]."""
    if not points:
        return None
    if len(points) == 1:
        return points[0]

    rewards = [float(p["reward_mean"]) for p in points]
    times = [float(p["time_mean"]) for p in points]
    r_min, r_max = min(rewards), max(rewards)
    t_min, t_max = min(times), max(times)
    r_span = r_max - r_min
    t_span = t_max - t_min

    best = points[0]
    best_score = float("-inf")
    for p, r, t in zip(points, rewards, times):
        r_norm = 0.5 if r_span < 1e-15 else (r - r_min) / r_span
        t_norm = 0.5 if t_span < 1e-15 else (t - t_min) / t_span
        score = r_norm - t_norm
        if score > best_score:
            best_score = score
            best = p
    return best


def build_mcts_extras(params: dict[str, Any]) -> dict[str, Any]:
    return {
        "base_optimizer": FIXED_BASE,
        "cost_function": FIXED_COST,
        "alpha": FIXED_ALPHA,
        "horizon": int(params["horizon"]),
        "terminal_cost_mode": FIXED_TERMINAL,
        "record_decisions": False,
        "iterations": int(params["iterations"]),
        "exploration_weight": float(params["exploration_weight"]),
        "depth": int(params["depth"]),
        "max_outcomes": int(params["max_outcomes"]),
        "max_expanded_actions": int(params["max_expanded_actions"]),
        "expansion_order": FIXED_EXPANSION_ORDER,
    }


def run_paired_episodes(params: dict[str, Any], *, trial: optuna.Trial, scenario: str, objective: int, episode_seeds: list[int], collapse_reward: float = COLLAPSE_REWARD) -> tuple[float, float]:
    """
    Roda episódios em série com as mesmas sementes.

    Retorna (média de reward, média de eval_seconds).
    Corta com TrialPruned se o primeiro episódio colapsar.
    Progresso vai no logger do Optuna (mesmo formato que Trial N finished).
    """
    logger = optuna.logging.get_logger("optuna")
    n_eps = len(episode_seeds)
    logger.info("Trial %s started. params=%s", trial.number, params)

    extras = build_mcts_extras(params)
    spec = EvalJobSpec(
        scenario=scenario,
        objective=objective,
        optimizer_key="mcts",
        extras=extras,
    )
    rewards: list[float] = []
    times: list[float] = []
    for i, seed in enumerate(episode_seeds):
        ep_no = i + 1
        logger.info(
            "Trial %s episode %s/%s starting (seed=%s)",
            trial.number,
            ep_no,
            n_eps,
            seed,
        )
        result = run_episode_job(
            EpisodeJob(spec=spec, episode_idx=i, seed=seed, quiet=True)
        )
        if not result["ok"]:
            raise RuntimeError(result["error"] or "episódio falhou")
        episode = result["episode"]
        reward = float(episode["reward"])
        eval_s = float(episode["eval_seconds"])
        logger.info(
            "Trial %s episode %s/%s done reward=%.4f eval_seconds=%.2f",
            trial.number,
            ep_no,
            n_eps,
            reward,
            eval_s,
        )
        if i == 0 and reward < collapse_reward:
            raise optuna.TrialPruned(
                f"colapso no 1º episódio: reward={reward}"
            )
        rewards.append(reward)
        times.append(eval_s)
    return sum(rewards) / len(rewards), sum(times) / len(times)


def _trial_to_point(trial: optuna.trial.FrozenTrial) -> dict[str, Any]:
    values = trial.values
    assert values is not None and len(values) == 2
    return {
        "number": trial.number,
        "params": effective_params_from_trial(trial),
        "reward_mean": float(values[0]),
        "time_mean": float(values[1]),
    }


def pareto_points(study: optuna.Study) -> list[dict[str, Any]]:
    return [_trial_to_point(t) for t in study.best_trials]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Busca biobjetivo (max reward, min tempo) dos hiperparâmetros MCTS "
            "com Optuna NSGA-II."
        ),
    )
    parser.add_argument(
        "--scenario",
        default=DEFAULT_SCENARIO,
        help=f"Cenário de ajuste. Padrão: {DEFAULT_SCENARIO}.",
    )
    parser.add_argument(
        "--objective",
        type=int,
        default=DEFAULT_OBJECTIVE,
        help=f"Objetivo de recompensa. Padrão: {DEFAULT_OBJECTIVE}.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Semente base dos episódios. Padrão: {DEFAULT_SEED}.",
    )
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=DEFAULT_NUM_EPISODES,
        help=f"Episódios por trial (sementes pareadas). Padrão: {DEFAULT_NUM_EPISODES}.",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=DEFAULT_N_TRIALS,
        help=f"Total de trials no study. Padrão: {DEFAULT_N_TRIALS}.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help=f"Processos Optuna em paralelo. Padrão: {DEFAULT_WORKERS}.",
    )
    parser.add_argument(
        "--storage",
        default=DEFAULT_STORAGE,
        help=f"SQLite do study. Padrão: {DEFAULT_STORAGE}.",
    )
    parser.add_argument(
        "--study-name",
        default=DEFAULT_STUDY_NAME,
        help=f"Nome do study. Padrão: {DEFAULT_STUDY_NAME}.",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Diretório dos JSONs (padrão: pasta do --storage).",
    )
    return parser.parse_args(argv)


def _storage_url(path: str) -> str:
    abs_path = Path(path).resolve()
    abs_path.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{abs_path}"


def _make_objective(*, scenario: str, objective: int, episode_seeds: list[int]):
    def objective_fn(trial: optuna.Trial) -> tuple[float, float]:
        silence_eval_noise()
        params = suggest_mcts_params(trial)
        return run_paired_episodes(
            params,
            trial=trial,
            scenario=scenario,
            objective=objective,
            episode_seeds=episode_seeds,
        )

    return objective_fn


def _worker_optimize(payload: dict[str, Any]) -> None:
    silence_eval_noise()
    study = optuna.load_study(
        study_name=payload["study_name"],
        storage=payload["storage_url"],
        sampler=NSGAIISampler(seed=payload["sampler_seed"]),
    )
    objective_fn = _make_objective(
        scenario=payload["scenario"],
        objective=payload["objective"],
        episode_seeds=payload["episode_seeds"],
    )
    study.optimize(
        objective_fn,
        n_trials=payload["n_trials"],
        catch=(Exception,),
    )


def create_study(*, storage_url: str, study_name: str, seed: int) -> optuna.Study:
    return optuna.create_study(
        study_name=study_name,
        storage=storage_url,
        directions=["maximize", "minimize"],
        sampler=NSGAIISampler(seed=seed),
        load_if_exists=True,
    )


def write_outputs(study: optuna.Study, *, out_dir: Path, episode_seeds: list[int], scenario: str, objective: int) -> tuple[Path, Path | None]:
    out_dir.mkdir(parents=True, exist_ok=True)
    points = pareto_points(study)
    pareto_path = out_dir / f"{study.study_name}_pareto.json"
    pareto_payload = {
        "scenario": scenario,
        "objective": objective,
        "episode_seeds": episode_seeds,
        "n_complete": len(
            [t for t in study.trials if t.state == TrialState.COMPLETE]
        ),
        "pareto": points,
    }
    pareto_path.write_text(
        json.dumps(pareto_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    knee = knee_from_pareto(points)
    best_path: Path | None = None
    if knee is not None:
        best_path = out_dir / f"{study.study_name}_best.json"
        best_payload = {
            "scenario": scenario,
            "objective": objective,
            "episode_seeds": episode_seeds,
            "knee": knee,
            "pareto": points,
            "fixed": {
                "base_optimizer": FIXED_BASE,
                "cost_function": FIXED_COST,
                "alpha": FIXED_ALPHA,
                "terminal": FIXED_TERMINAL,
                "expansion_order": FIXED_EXPANSION_ORDER,
            },
        }
        best_path.write_text(
            json.dumps(best_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return pareto_path, best_path


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.num_episodes < 1:
        raise SystemExit("--num-episodes deve ser >= 1")
    if args.trials < 1:
        raise SystemExit("--trials deve ser >= 1")
    if args.workers < 1:
        raise SystemExit("--workers deve ser >= 1")

    silence_eval_noise()
    storage_url = _storage_url(args.storage)
    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else Path(args.storage).resolve().parent
    )
    episode_seeds = derive_episode_seeds(args.seed, args.num_episodes)

    study = create_study(
        storage_url=storage_url,
        study_name=args.study_name,
        seed=args.seed,
    )
    already = len(
        [t for t in study.trials if t.state == TrialState.COMPLETE]
    )
    remaining = max(0, args.trials - already)
    if remaining == 0:
        print(
            f"Study '{args.study_name}' já tem {already} trials COMPLETE "
            f"(meta={args.trials}). Pulando optimize.",
            flush=True,
        )
    else:
        workers = min(args.workers, remaining)
        # Distribui os trials restantes; o resto vai para os primeiros workers.
        base, extra = divmod(remaining, workers)
        quotas = [base + (1 if i < extra else 0) for i in range(workers)]
        print(
            f"Optuna NSGA-II | scenario={args.scenario} obj={args.objective} "
            f"episodes={args.num_episodes} trials={args.trials} "
            f"(já={already}, restam={remaining}) workers={workers}",
            flush=True,
        )
        print(f"sementes={episode_seeds}", flush=True)
        print(f"storage={storage_url}", flush=True)

        if workers == 1:
            objective_fn = _make_objective(
                scenario=args.scenario,
                objective=args.objective,
                episode_seeds=episode_seeds,
            )
            study.optimize(
                objective_fn,
                n_trials=quotas[0],
                catch=(Exception,),
            )
        else:
            payloads = [
                {
                    "study_name": args.study_name,
                    "storage_url": storage_url,
                    "sampler_seed": args.seed + i,
                    "scenario": args.scenario,
                    "objective": args.objective,
                    "episode_seeds": episode_seeds,
                    "n_trials": n,
                }
                for i, n in enumerate(quotas)
                if n > 0
            ]
            ctx = mp.get_context("spawn")
            with ctx.Pool(processes=len(payloads)) as pool:
                pool.map(_worker_optimize, payloads)

    # Recarrega para refletir trials dos workers.
    study = optuna.load_study(
        study_name=args.study_name,
        storage=storage_url,
    )
    points = pareto_points(study)
    knee = knee_from_pareto(points)
    pareto_path, best_path = write_outputs(
        study,
        out_dir=out_dir,
        episode_seeds=episode_seeds,
        scenario=args.scenario,
        objective=args.objective,
    )

    print("\n=== Fronteira de Pareto ===", flush=True)
    for p in sorted(points, key=lambda x: (-x["reward_mean"], x["time_mean"])):
        print(
            f"  #{p['number']}: reward={p['reward_mean']:.1f} "
            f"time={p['time_mean']:.1f}s  {p['params']}",
            flush=True,
        )
    if knee is not None:
        print("\n=== Joelho sugerido ===", flush=True)
        print(
            f"  #{knee['number']}: reward={knee['reward_mean']:.1f} "
            f"time={knee['time_mean']:.1f}s  {knee['params']}",
            flush=True,
        )
    print(f"\npareto → {pareto_path}", flush=True)
    if best_path is not None:
        print(f"best   → {best_path}", flush=True)


if __name__ == "__main__":
    # Evita import pesado de warnings do Gym no processo pai antes do spawn.
    os.environ.setdefault("PYTHONWARNINGS", "ignore")
    main()
