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
from q_learning_gridworld.training import (
    TrainingEpisodeResult,
    evaluate_agent,
    train_agent,
)


OUTPUT_DIR = Path("outputs")
ROLLING_WINDOW = 50


def run_config(
    config: ExperimentConfig,
) -> tuple[list[TrainingEpisodeResult], list[TrainingEpisodeResult], int]:
    env = GridWorldEnv(
        size=config.size,
        moving_target=config.moving_target,
        enemy_count=config.enemy_count,
        moving_enemies=config.moving_enemies,
        seed=config.seed,
        normal_reward=config.normal_reward,
        enemy_reward=config.enemy_reward,
        target_reward=config.target_reward,
        fixed_agent_position=config.fixed_agent_position,
        fixed_target_position=config.fixed_target_position,
        fixed_enemy1_position=config.fixed_enemy1_position,
        fixed_enemy2_position=config.fixed_enemy2_position,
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
    evaluation_results = evaluate_agent(
        env=env,
        agent=agent,
        episodes=100,
        max_steps_per_episode=config.max_steps_per_episode,
    )
    return results, evaluation_results, len(agent.q_table)


def curriculum_configs() -> list[ExperimentConfig]:
    return [
        ExperimentConfig(
            name="target_only",
            size=7,
            moving_target=False,
            enemy_count=0,
            moving_enemies=False,
            episodes=5000,
            max_steps_per_episode=100,
            epsilon=1.0,
            epsilon_decay=0.997,
            min_epsilon=0.05,
            normal_reward=-1,
            enemy_reward=-300,
            target_reward=30,
            seed=101,
        ),
        ExperimentConfig(
            name="fixed_two_stationary_enemies",
            size=7,
            moving_target=False,
            enemy_count=2,
            moving_enemies=False,
            fixed_enemy1_position=(2, 2),
            fixed_enemy2_position=(4, 4),
            episodes=5000,
            max_steps_per_episode=100,
            epsilon=1.0,
            epsilon_decay=0.997,
            min_epsilon=0.05,
            normal_reward=-1,
            enemy_reward=-300,
            target_reward=30,
            seed=151,
        ),
        ExperimentConfig(
            name="one_stationary_enemy",
            size=7,
            moving_target=False,
            enemy_count=1,
            moving_enemies=False,
            episodes=5000,
            max_steps_per_episode=100,
            epsilon=1.0,
            epsilon_decay=0.997,
            min_epsilon=0.05,
            normal_reward=-1,
            enemy_reward=-300,
            target_reward=30,
            seed=202,
        ),
        ExperimentConfig(
            name="two_stationary_enemies",
            size=7,
            moving_target=False,
            enemy_count=2,
            moving_enemies=False,
            episodes=5000,
            max_steps_per_episode=100,
            epsilon=1.0,
            epsilon_decay=0.997,
            min_epsilon=0.05,
            normal_reward=-1,
            enemy_reward=-300,
            target_reward=30,
            seed=303,
        ),
        ExperimentConfig(
            name="two_moving_enemies",
            size=7,
            moving_target=False,
            enemy_count=2,
            moving_enemies=True,
            episodes=5000,
            max_steps_per_episode=100,
            epsilon=1.0,
            epsilon_decay=0.997,
            min_epsilon=0.05,
            normal_reward=-1,
            enemy_reward=-300,
            target_reward=30,
            seed=404,
        ),
        ExperimentConfig(
            name="moving_target_and_enemies",
            size=7,
            moving_target=True,
            enemy_count=2,
            moving_enemies=True,
            episodes=5000,
            max_steps_per_episode=100,
            epsilon=1.0,
            epsilon_decay=0.997,
            min_epsilon=0.05,
            normal_reward=-1,
            enemy_reward=-300,
            target_reward=30,
            seed=505,
        ),
    ]


def main() -> None:
    configs = curriculum_configs()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    evaluation_summary_rows = []
    reward_series = {}
    target_rate_series = {}
    enemy_collision_rate_series = {}
    epsilon_series = {}

    for config in configs:
        results, evaluation_results, q_table_size = run_config(config)
        summary_rows.append(summary_row(config, results, q_table_size))
        evaluation_summary_rows.append(
            summary_row(config, evaluation_results, q_table_size)
        )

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
    write_summary_csv(evaluation_summary_rows, OUTPUT_DIR / "evaluation_summary.csv")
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
    plot_curves(
        {"target_only": reward_series["target_only"]},
        OUTPUT_DIR / "target_only_reward_curve.png",
        "Rolling Average Total Reward",
        start_episode=ROLLING_WINDOW,
    )
    plot_curves(
        {"target_only": target_rate_series["target_only"]},
        OUTPUT_DIR / "target_only_target_rate_curve.png",
        "Rolling Target Success Rate",
        start_episode=ROLLING_WINDOW,
    )

    print(f"Wrote experiment artifacts to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
