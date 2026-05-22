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
    )
    return results, len(agent.q_table)


def main() -> None:
    configs = [
        ExperimentConfig(
            name="stationary_target",
            moving_target=False,
            episodes=1000,
            max_steps_per_episode=100,
            seed=101,
        ),
        ExperimentConfig(
            name="moving_target",
            moving_target=True,
            episodes=1000,
            max_steps_per_episode=100,
            seed=202,
        ),
    ]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    reward_series = {}
    target_rate_series = {}
    enemy_collision_rate_series = {}

    for config in configs:
        results, q_table_size = run_config(config)
        summary_rows.append(summary_row(config, results, q_table_size))

        reward_series[config.name] = rolling_average(
            [result.total_reward for result in results],
            window=ROLLING_WINDOW,
        )
        target_rate_series[config.name] = rolling_rate(
            [result.reached_target for result in results],
            window=ROLLING_WINDOW,
        )
        enemy_collision_rate_series[config.name] = rolling_rate(
            [result.hit_enemy for result in results],
            window=ROLLING_WINDOW,
        )

    write_summary_csv(summary_rows, OUTPUT_DIR / "experiment_summary.csv")
    plot_curves(
        reward_series,
        OUTPUT_DIR / "reward_curve.png",
        "Rolling Average Total Reward",
    )
    plot_curves(
        target_rate_series,
        OUTPUT_DIR / "target_rate_curve.png",
        "Rolling Target Success Rate",
    )
    plot_curves(
        enemy_collision_rate_series,
        OUTPUT_DIR / "enemy_collision_rate_curve.png",
        "Rolling Enemy Collision Rate",
    )

    print(f"Wrote experiment artifacts to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
