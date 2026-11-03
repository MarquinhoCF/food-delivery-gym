import numpy as np
import pytest

from food_delivery_gym.main.optimizer.optimizer_gym.nearest_driver_optimizer_gym import (
    NearestDriverOptimizerGym,
)
from food_delivery_gym.main.optimizer.optimizer_gym.rollout_optimizer_gym import RolloutOptimizerGym
from food_delivery_gym.main.optimizer.terminal_cost.features import FEATURE_NAMES
from food_delivery_gym.main.optimizer.terminal_cost.mlp_model import (
    MlpTerminalCostModel,
    fit_mlp_full,
    mlp_model_path,
)

from food_delivery_gym.test.conftest import TINY, make_env


def _constant_mlp(bias: float, alpha: float = 0.9) -> MlpTerminalCostModel:
    # Rede que ignora a entrada e devolve bias (após desfazer a padronização do alvo).
    return MlpTerminalCostModel(
        w1=np.zeros((64, len(FEATURE_NAMES))),
        b1=np.zeros(64),
        w2=np.zeros((64, 64)),
        b2=np.zeros(64),
        w3=np.zeros((1, 64)),
        b3=np.array([0.0]),
        feature_mean=np.zeros(len(FEATURE_NAMES)),
        feature_std=np.ones(len(FEATURE_NAMES)),
        target_mean=bias,
        target_std=1.0,
        alpha=alpha,
    )


def test_mlp_constant_bias_predict():
    model = _constant_mlp(-7.5)
    features = np.ones(len(FEATURE_NAMES))
    assert model.predict(features) == pytest.approx(-7.5)


def test_rollout_loads_mlp(tmp_path, monkeypatch):
    env = make_env(TINY, seed=5, reward_objective=3)
    scenario = type(env).SCENARIO_NAME
    model = _constant_mlp(-3.0)
    path = mlp_model_path(scenario, 3, "nearest_driver", tmp_path)
    model.save(path, scenario=scenario, objective=3, base_key="nearest_driver")

    monkeypatch.setattr(
        "food_delivery_gym.main.optimizer.terminal_cost.linear_model.DEFAULT_ROOT", tmp_path
    )
    optimizer = RolloutOptimizerGym(
        env,
        base_optimizer_cls=NearestDriverOptimizerGym,
        alpha=0.9,
        horizon=2,
        terminal_cost_mode="mlp",
    )
    assert optimizer.terminal_cost_to_go(env) == pytest.approx(-3.0)


def test_fit_mlp_full_runs_on_tiny_synthetic():
    rng = np.random.default_rng(0)
    features = rng.normal(size=(80, len(FEATURE_NAMES)))
    returns = features[:, 0] + 0.5 * features[:, 1]
    episode_id = np.repeat(np.arange(10), 8)
    model = fit_mlp_full(features, returns, episode_id, alpha=0.9, seed=0)
    pred = model.predict(features[0])
    assert np.isfinite(pred)
