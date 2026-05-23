"""Experiment helpers for comparing grid-world training runs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from q_learning_gridworld.agent import QLearningAgent
from q_learning_gridworld.environment import AGENT_ACTIONS, GridWorldEnv, Position
from q_learning_gridworld.training import TrainingEpisodeResult, train_agent


@dataclass
class ExperimentConfig:
    """Configuration for one Q-learning training experiment."""

    name: str
    size: int = 7
    moving_target: bool = False
    enemy_count: int = 2
    moving_enemies: bool = True
    episodes: int = 1000
    max_steps_per_episode: int = 100
    learning_rate: float = 0.1
    discount_factor: float = 0.95
    epsilon: float = 0.1
    epsilon_decay: float | None = None
    min_epsilon: float = 0.01
    normal_reward: float = -1
    enemy_reward: float = -300
    target_reward: float = 30
    seed: int | None = None
    fixed_agent_position: Position | None = None
    fixed_target_position: Position | None = None
    fixed_enemy1_position: Position | None = None
    fixed_enemy2_position: Position | None = None


def summarize_results(results: list[TrainingEpisodeResult]) -> dict[str, float | int]:
    """Return aggregate metrics for a set of training episode results."""

    if not results:
        raise ValueError("results must not be empty")

    episode_count = len(results)
    return {
        "episodes": episode_count,
        "average_reward": sum(result.total_reward for result in results)
        / episode_count,
        "average_steps": sum(result.steps for result in results) / episode_count,
        "target_rate": sum(result.reached_target for result in results) / episode_count,
        "enemy_collision_rate": sum(result.hit_enemy for result in results)
        / episode_count,
    }


def run_experiment(config: ExperimentConfig) -> dict[str, Any]:
    """Run one configured training experiment and return summary data."""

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

    return {
        "name": config.name,
        "size": config.size,
        "moving_target": config.moving_target,
        "enemy_count": config.enemy_count,
        "moving_enemies": config.moving_enemies,
        "summary": summarize_results(results),
        "q_table_size": len(agent.q_table),
    }


def run_default_experiments() -> list[dict[str, Any]]:
    """Run the default stationary-target and moving-target experiments."""

    configs = [
        ExperimentConfig(
            name="stationary_target",
            moving_target=False,
            episodes=25,
            max_steps_per_episode=50,
            epsilon=1.0,
            epsilon_decay=0.995,
            min_epsilon=0.05,
            seed=1,
        ),
        ExperimentConfig(
            name="moving_target",
            moving_target=True,
            episodes=25,
            max_steps_per_episode=50,
            epsilon=1.0,
            epsilon_decay=0.995,
            min_epsilon=0.05,
            seed=1,
        ),
    ]

    return [run_experiment(config) for config in configs]
