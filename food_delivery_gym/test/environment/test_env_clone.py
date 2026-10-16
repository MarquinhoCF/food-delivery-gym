import copy

import pytest

from food_delivery_gym.main.environment.env_clone import capture_wakes
from food_delivery_gym.main.generator.poisson_order_generator import PoissonOrderGenerator
from food_delivery_gym.main.optimizer.optimizer_gym.first_driver_optimizer_gym import FirstDriverOptimizerGym
from food_delivery_gym.main.optimizer.optimizer_gym.rollout_optimizer_gym import RolloutOptimizerGym

from food_delivery_gym.test.conftest import (
    STRESS,
    TINY,
    assert_envs_consistent,
    assert_obs_equal,
    make_env,
    rng_snapshot,
    structural_snapshot,
)


def _step_first_driver(env, n_steps: int):
    results = []
    for _ in range(n_steps):
        obs, reward, terminated, truncated, _ = env.step(0)
        results.append((obs, reward, terminated, truncated, env.simpy_env.now,
                        None if env.current_order is None else env.current_order.order_id))
        if terminated or truncated:
            break
    return results


def test_clone_structural_fidelity():
    env = make_env(TINY, seed=7)
    env.step(0)
    env.step(0)
    cloned = env.clone()

    assert structural_snapshot(env) == structural_snapshot(cloned)
    assert cloned.simpy_env is not env.simpy_env
    assert cloned.simpy_env.rng_factory is not env.simpy_env.rng_factory
    assert_obs_equal(env.get_observation(), cloned.get_observation())


def test_clone_same_rng_same_trajectory():
    env = make_env(TINY, seed=21)
    _step_first_driver(env, n_steps=2)

    cloned = env.clone()
    original_results = _step_first_driver(env, n_steps=6)
    cloned_results = _step_first_driver(cloned, n_steps=6)

    assert len(original_results) == len(cloned_results)
    for (obs_a, reward_a, term_a, trunc_a, now_a, order_a), (obs_b, reward_b, term_b, trunc_b, now_b, order_b) in zip(
        original_results, cloned_results
    ):
        assert_obs_equal(obs_a, obs_b)
        assert reward_a == pytest.approx(reward_b)
        assert (term_a, trunc_a, now_a, order_a) == (term_b, trunc_b, now_b, order_b)


def test_clone_rng_isolation():
    env = make_env(TINY, seed=33)
    _step_first_driver(env, n_steps=2)

    clone_run = env.clone()
    clone_control = env.clone()

    clone_run.step(0)

    orig_obs, orig_reward, orig_term, orig_trunc, _ = env.step(0)
    ctrl_obs, ctrl_reward, ctrl_term, ctrl_trunc, _ = clone_control.step(0)

    assert_obs_equal(orig_obs, ctrl_obs)
    assert orig_reward == pytest.approx(ctrl_reward)
    assert (orig_term, orig_trunc, env.simpy_env.now) == (ctrl_term, ctrl_trunc, clone_control.simpy_env.now)

    two_a = env.clone()
    two_b = env.clone()
    a_results = _step_first_driver(two_a, n_steps=4)
    b_results = _step_first_driver(two_b, n_steps=4)
    assert len(a_results) == len(b_results)
    for left, right in zip(a_results, b_results):
        assert_obs_equal(left[0], right[0])
        assert left[1:] == right[1:]


def test_rollout_select_driver_smoke():
    env = make_env(TINY, seed=9)
    optimizer = RolloutOptimizerGym(
        env,
        base_optimizer_cls=FirstDriverOptimizerGym,
        horizon=1,
    )
    obs = env.get_observation()
    order = env.get_current_order()
    action = optimizer.assign_driver_to_order(obs, order)
    assert action in range(env.num_drivers)

    env.step(action)
    assert env.simpy_env.now >= 0


def test_clone_stress_short_horizon():
    env = make_env(STRESS, seed=101)
    _step_first_driver(env, n_steps=3)
    cloned = env.clone()
    original_results = _step_first_driver(env, n_steps=8)
    cloned_results = _step_first_driver(cloned, n_steps=8)
    assert len(original_results) == len(cloned_results)
    for left, right in zip(original_results, cloned_results):
        assert_obs_equal(left[0], right[0])
        assert left[1] == pytest.approx(right[1])
        assert left[2:] == right[2:]


def _lockstep_until_done(env_a, env_b, action_fn, context: str, max_steps: int = 400):
    """Avança os dois ambientes com a mesma ação e o mesmo RNG copiado no clone."""
    for step_idx in range(max_steps):
        assert_envs_consistent(env_a, env_b, context=f"{context} antes do step {step_idx}")

        if env_a.current_order is None:
            assert env_b.current_order is None
            return step_idx

        action = action_fn(step_idx, env_a)
        assert action == action_fn(step_idx, env_b)

        obs_a, reward_a, term_a, trunc_a, _ = env_a.step(action)
        obs_b, reward_b, term_b, trunc_b, _ = env_b.step(action)

        assert_obs_equal(obs_a, obs_b)
        assert reward_a == pytest.approx(reward_b), f"{context} reward no step {step_idx}"
        assert (term_a, trunc_a) == (term_b, trunc_b), f"{context} flags no step {step_idx}"
        assert env_a.simpy_env.now == env_b.simpy_env.now
        order_a = None if env_a.current_order is None else env_a.current_order.order_id
        order_b = None if env_b.current_order is None else env_b.current_order.order_id
        assert order_a == order_b, f"{context} current_order no step {step_idx}"
        assert_envs_consistent(env_a, env_b, context=f"{context} depois do step {step_idx}")

        if term_a or trunc_a:
            return step_idx + 1

    raise AssertionError(f"{context}: episódio não terminou em {max_steps} steps")


@pytest.mark.parametrize("seed", [0, 1, 7, 21, 42, 99, 1234])
@pytest.mark.parametrize("scenario", [TINY, STRESS], ids=["tiny", "stress"])
def test_clone_lockstep_full_episode_forced_rng(seed, scenario):
    """Clona no início, força o mesmo RNG e a mesma política, e compara cada step até o fim."""
    env = make_env(scenario, seed=seed)
    cloned = env.clone()
    assert_envs_consistent(env, cloned, context=f"seed={seed} logo após clone")

    def action_fn(step_idx, current_env):
        return step_idx % current_env.num_drivers

    steps = _lockstep_until_done(env, cloned, action_fn, context=f"seed={seed}")
    assert steps >= 1


@pytest.mark.parametrize("seed", [3, 17, 88])
def test_clone_at_every_decision_then_lockstep_rest(seed):
    """Em cada ponto de decisão, clona o estado atual e reproduz o restante do episódio."""
    env = make_env(STRESS, seed=seed)
    max_decisions = 80

    for decision_idx in range(max_decisions):
        if env.current_order is None:
            break

        clone_a = env.clone()
        clone_b = env.clone()
        assert_envs_consistent(env, clone_a, context=f"seed={seed} decisão {decision_idx} clone_a")
        assert_envs_consistent(clone_a, clone_b, context=f"seed={seed} decisão {decision_idx} dois clones")

        def rest_action_fn(step_idx, current_env, offset=decision_idx):
            return (offset + step_idx) % current_env.num_drivers

        _lockstep_until_done(
            clone_a,
            clone_b,
            rest_action_fn,
            context=f"seed={seed} restante a partir da decisão {decision_idx}",
        )

        action = decision_idx % env.num_drivers
        _, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break
    else:
        raise AssertionError("episódio não terminou no limite de decisões")


@pytest.mark.parametrize("seed", [5, 34])
def test_clone_of_clone_matches_source(seed):
    env = make_env(STRESS, seed=seed)
    _step_first_driver(env, n_steps=4)
    first = env.clone()
    second = first.clone()
    assert_envs_consistent(env, first, context="clone direto")
    assert_envs_consistent(env, second, context="clone do clone")
    assert_envs_consistent(first, second, context="dois níveis de clone")

    def action_fn(step_idx, current_env):
        return step_idx % current_env.num_drivers

    _lockstep_until_done(env, second, action_fn, context=f"seed={seed} clone-de-clone")


def _poisson_generator(env):
    generators = [generator for generator in env.simpy_env.generators if isinstance(generator, PoissonOrderGenerator)]
    assert len(generators) == 1
    return generators[0]


def _future_arrivals(env) -> list:
    generator = _poisson_generator(env)
    pending_index = generator.current_order_id - 1
    return list(generator.arrival_times[pending_index:])


def _non_generate_wakes(env) -> list[tuple]:
    return sorted(
        (wake.co_name, round(wake.remaining, 10))
        for wake in capture_wakes(env.simpy_env)
        if wake.co_name != "generate"
    )


def test_resample_requires_scenario_seed():
    env = make_env(TINY, seed=7)
    with pytest.raises(ValueError, match="scenario_seed"):
        env.clone(future="resample")


def test_resample_does_not_touch_source_future():
    env = make_env(TINY, seed=11)
    assert _future_arrivals(env), "o instante do clone ainda precisa ter demanda não realizada"

    arrivals_before = copy.deepcopy(_poisson_generator(env).arrival_times)
    rng_before = rng_snapshot(env)

    cloned = env.clone(future="resample", scenario_seed=99)

    assert _poisson_generator(env).arrival_times == arrivals_before
    assert rng_snapshot(env) == rng_before
    assert _future_arrivals(cloned) != _future_arrivals(env)
    assert rng_snapshot(cloned) != rng_before


def _play(env, n_steps: int):
    results = []
    for step_idx in range(n_steps):
        if env.current_order is None:
            break
        action = step_idx % env.num_drivers
        obs, reward, terminated, truncated, _info = env.step(action)
        order_id = None if env.current_order is None else env.current_order.order_id
        results.append((obs, reward, terminated, truncated, env.simpy_env.now, order_id))
        if terminated or truncated:
            break
    return results


def _trajectory(results):
    return [(reward, terminated, truncated, now, order_id) for _obs, reward, terminated, truncated, now, order_id in results]


def test_resampled_steps_leave_source_matching_copy():
    env = make_env(TINY, seed=11)
    assert _future_arrivals(env), "o instante do clone ainda precisa ter demanda não realizada"

    controle = env.clone()
    reamostrado = env.clone(future="resample", scenario_seed=99)
    assert _future_arrivals(reamostrado) != _future_arrivals(env)

    resampled_results = _play(reamostrado, n_steps=4)
    assert resampled_results

    real_results = _play(env, n_steps=4)
    control_results = _play(controle, n_steps=4)
    assert len(real_results) == len(control_results) >= 1

    for (obs_real, reward_real, term_real, trunc_real, now_real, order_real), (
        obs_control, reward_control, term_control, trunc_control, now_control, order_control
    ) in zip(real_results, control_results):
        assert_obs_equal(obs_real, obs_control)
        assert reward_real == pytest.approx(reward_control)
        assert (term_real, trunc_real, now_real, order_real) == (term_control, trunc_control, now_control, order_control)

    assert _trajectory(real_results) != _trajectory(resampled_results)


def test_resample_same_seed_shares_scenario_and_diverges_across_seeds():
    env = make_env(TINY, seed=21)
    _step_first_driver(env, n_steps=1)

    clone_a = env.clone(future="resample", scenario_seed=5)
    clone_b = env.clone(future="resample", scenario_seed=5)
    clone_c = env.clone(future="resample", scenario_seed=6)

    assert _future_arrivals(clone_a) == _future_arrivals(clone_b)
    assert _future_arrivals(clone_a) != _future_arrivals(clone_c)
    assert clone_a.orders_generated == clone_b.orders_generated
    assert clone_a.orders_generated == _poisson_generator(clone_a).get_number_of_orders_generated()

    def action_fn(step_idx, current_env):
        return step_idx % current_env.num_drivers

    steps = _lockstep_until_done(clone_a, clone_b, action_fn, context="resample mesma semente")
    assert steps >= 1


def test_resample_keeps_realized_timeouts():
    env = make_env(STRESS, seed=3)
    _step_first_driver(env, n_steps=4)

    source_waits = _non_generate_wakes(env)
    assert source_waits, "esperava algum timeout já realizado além do gerador de pedidos"

    cloned = env.clone(future="resample", scenario_seed=8)
    assert _non_generate_wakes(cloned) == source_waits


def test_rollout_shares_one_resampled_scenario_per_decision():
    env = make_env(TINY, seed=4)
    optimizer = RolloutOptimizerGym(env, horizon=0, record_decisions=True, scenario_seed=123)
    calls = []
    original_clone = env.clone

    def tracking_clone(*, future="copy", scenario_seed=None):
        calls.append((future, scenario_seed))
        return original_clone(future=future, scenario_seed=scenario_seed)

    optimizer.gym_env.clone = tracking_clone
    optimizer.select_driver({}, env.get_drivers(), None)

    assert len(calls) == env.num_drivers
    assert {future for future, _ in calls} == {"resample"}
    assert len({seed for _, seed in calls}) == 1
    assert optimizer.decision_log[-1]["scenario_seed"] == calls[0][1]

    optimizer.select_driver({}, env.get_drivers(), None)
    first_seed = calls[0][1]
    second_seed = calls[env.num_drivers][1]
    assert first_seed != second_seed


def test_clone_shares_immutable_config_keeps_map_rng_private():
    env = make_env(TINY, seed=17)
    _step_first_driver(env, n_steps=1)
    src_map = env.simpy_env.map
    src_map_rng = src_map.rng
    src_points = dict(src_map.generated_points)
    src_est = env.simpy_env.state.establishments[0]
    src_catalog = src_est.catalog

    copied = env.clone()
    resampled = env.clone(future="resample", scenario_seed=42)

    for cloned in (copied, resampled):
        clone_map = cloned.simpy_env.map
        assert clone_map is not src_map
        assert clone_map.rng is not src_map_rng
        assert clone_map.generated_points is not src_map.generated_points
        assert clone_map.size is src_map.size or clone_map.size == src_map.size
        clone_est = cloned.simpy_env.state.establishments[0]
        assert clone_est is not src_est
        assert clone_est.catalog is src_catalog

    map_rng_before = rng_snapshot(env)["map"]
    resampled.simpy_env.map.random_point(not_repeated=True)
    assert rng_snapshot(env)["map"] == map_rng_before
    assert src_map.generated_points == src_points
