from importlib.resources import files
import time

from food_delivery_gym.main.cost.weighted_score_cost_function import WeightedScoreCostFunction
from food_delivery_gym.main.environment.env_mode import EnvMode
from food_delivery_gym.main.environment.food_delivery_gym_env import FoodDeliveryGymEnv
from food_delivery_gym.main.optimizer.optimizer_gym.lowest_cost_driver_optimizer_gym import (
    LowestCostDriverOptimizerGym,
)
from food_delivery_gym.main.optimizer.optimizer_gym.monte_carlo_tree_search_optimizer_gym import (
    MonteCarloTreeSearchOptimizerGym,
)

SEED = 101010
N_DECISIONS = 30


def main():
    scenario_path = str(files("food_delivery_gym.main.scenarios").joinpath("complex.json"))

    gym_env = FoodDeliveryGymEnv(
        scenario_json_file_path=scenario_path,
        reward_objective=1,
        mode=EnvMode.TRAINING,
    )
    
    optimizer = MonteCarloTreeSearchOptimizerGym(
        gym_env,
        base_optimizer_cls=LowestCostDriverOptimizerGym,
        base_optimizer_kwargs={"cost_function": WeightedScoreCostFunction()},
        alpha=0.9,
        horizon=10,
        record_decisions=False,
        scenario_seed=SEED,
        terminal_cost_mode="0",
        iterations=32,
        exploration_weight=1.0,
        depth=4,
        max_outcomes=1,
        max_expanded_actions=3,
        expansion_order="heuristic",
    )
    optimizer.prepare_episode(seed=SEED)
    print(optimizer.get_title(), flush=True)

    for i in range(N_DECISIONS):
        if optimizer.done or optimizer.truncated:
            break
        order = gym_env.get_current_order()
        if order is None:
            break
        t0 = time.perf_counter()
        action = optimizer.assign_driver_to_order(optimizer.state, order)
        optimizer.state, _reward, optimizer.done, optimizer.truncated, _info = gym_env.step(action)
        print(f"decisão {i + 1}: action={action} {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
