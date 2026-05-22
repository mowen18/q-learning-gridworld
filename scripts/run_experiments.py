"""Run reproducible Q-learning grid-world experiments and save artifacts."""

from __future__ import annotations

from pathlib import Path

from q_learning_gridworld.agent import QLearningAgent
from q_learning_gridworld.environment import AGENT_ACTIONS, GridWorldEnv
from q_learning_gridworld.experiments import ExperimentConfig
from q_learning_gridworld.plotting import (
    plot_curves,
    rolling_average,
    rolling_rate,
    summary_row,
    write_summary_csv,
)
from q_learning_gridworld.training import TrainingEpisodeResult, train_agent


OUTPUT_DIR = Path("outputs")
ROLLING_WINDOW = 50


def run_config(
    config: ExperimentConfig,
) -> tuple[list[TrainingEpisodeResult], int]:
    env = GridWorldEnv(
        size=config.size,
        moving_target=config.moving_target,
        seed=config.seed,
    )
    agent = QLearningAgent(
        actions=AGENT_ACTIONS.keys(),
        learning_rate=config.learning_rate,
        discount_factor=config.discount_factor,
        epsilon=config.epsilon,
        seed=config.seed,
    )
    results = train_agent(
        env=env,
        agent=agent,
        episodes=config.episodes,
        max_steps_per_episode=config.max_steps_per_episode,
        epsilon_decay=config.epsilon_decay,
        min_epsilon=config.min_epsilon,
    )
    return results, len(agent.q_table)


def main() -> None:
    configs = [
        ExperimentConfig(
            name="baseline_rewards",
            size=8,
            moving_target=False,
            episodes=3000,
            max_steps_per_episode=100,
            epsilon=1.0,
            epsilon_decay=0.995,
            min_epsilon=0.05,
            normal_reward=-1,
            enemy_reward=-300,
            target_reward=30,
            seed=101,
        ),
        ExperimentConfig(
            name="less_harsh_enemy_penalty",
            size=8,
            moving_target=False,
            episodes=3000,
            max_steps_per_episode=100,
            epsilon=1.0,
            epsilon_decay=0.995,
            min_epsilon=0.05,
            normal_reward=-1,
            enemy_reward=-100,
            target_reward=30,
            seed=202,
        ),
        ExperimentConfig(
            name="balanced_rewards",
            size=8,
            moving_target=False,
            episodes=3000,
            max_steps_per_episode=100,
            epsilon=1.0,
            epsilon_decay=0.995,
            min_epsilon=0.05,
            normal_reward=-1,
            enemy_reward=-50,
            target_reward=50,
            seed=303,
        ),
        ExperimentConfig(
            name="target_heavy_rewards",
            size=8,
            moving_target=False,
            episodes=3000,
            max_steps_per_episode=100,
            epsilon=1.0,
            epsilon_decay=0.995,
            min_epsilon=0.05,
            normal_reward=-1,
            enemy_reward=-50,
            target_reward=100,
            seed=404,
        ),
        ExperimentConfig(
            name="low_step_cost_rewards",
            size=8,
            moving_target=False,
            episodes=3000,
            max_steps_per_episode=100,
            epsilon=1.0,
            epsilon_decay=0.995,
            min_epsilon=0.05,
            normal_reward=-0.1,
            enemy_reward=-50,
            target_reward=50,
            seed=505,
        ),
    ]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    reward_series = {}
    target_rate_series = {}
    enemy_collision_rate_series = {}
    epsilon_series = {}

    for config in configs:
        results, q_table_size = run_config(config)
        summary_rows.append(summary_row(config, results, q_table_size))

        reward_series[config.name] = rolling_average(
            [result.total_reward for result in results],
            window=ROLLING_WINDOW,
            drop_partial=True,
        )
        target_rate_series[config.name] = rolling_rate(
            [result.reached_target for result in results],
            window=ROLLING_WINDOW,
            drop_partial=True,
        )
        enemy_collision_rate_series[config.name] = rolling_rate(
            [result.hit_enemy for result in results],
            window=ROLLING_WINDOW,
            drop_partial=True,
        )
        epsilon_series[config.name] = [result.epsilon_end for result in results]

    write_summary_csv(summary_rows, OUTPUT_DIR / "experiment_summary.csv")
    plot_curves(
        reward_series,
        OUTPUT_DIR / "reward_curve.png",
        "Rolling Average Total Reward",
        start_episode=ROLLING_WINDOW,
    )
    plot_curves(
        target_rate_series,
        OUTPUT_DIR / "target_rate_curve.png",
        "Rolling Target Success Rate",
        start_episode=ROLLING_WINDOW,
    )
    plot_curves(
        enemy_collision_rate_series,
        OUTPUT_DIR / "enemy_collision_rate_curve.png",
        "Rolling Enemy Collision Rate",
        start_episode=ROLLING_WINDOW,
    )
    plot_curves(
        epsilon_series,
        OUTPUT_DIR / "epsilon_curve.png",
        "Epsilon",
    )

    print(f"Wrote experiment artifacts to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
