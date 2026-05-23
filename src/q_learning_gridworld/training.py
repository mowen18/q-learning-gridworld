"""Training loop helpers for the grid-world project."""

from __future__ import annotations

from dataclasses import dataclass

from q_learning_gridworld.agent import QLearningAgent
from q_learning_gridworld.environment import ENEMY_REWARD, TARGET_REWARD, GridWorldEnv


@dataclass
class TrainingEpisodeResult:
    """Summary metrics for one training episode."""

    episode: int
    total_reward: float
    steps: int
    reached_target: bool
    hit_enemy: bool
    epsilon_end: float


def train_agent(
    env: GridWorldEnv,
    agent: QLearningAgent,
    episodes: int = 1000,
    max_steps_per_episode: int = 100,
    epsilon_decay: float | None = None,
    min_epsilon: float = 0.01,
) -> list[TrainingEpisodeResult]:
    """Train an agent in the environment and return per-episode summaries."""

    if episodes < 1:
        raise ValueError("episodes must be at least 1")

    if max_steps_per_episode < 1:
        raise ValueError("max_steps_per_episode must be at least 1")

    if epsilon_decay is not None and epsilon_decay <= 0:
        raise ValueError("epsilon_decay must be positive")

    if min_epsilon < 0:
        raise ValueError("min_epsilon must be non-negative")

    results = []

    for episode in range(1, episodes + 1):
        state = env.reset()
        total_reward = 0.0
        steps = 0
        reached_target = False
        hit_enemy = False

        for _ in range(max_steps_per_episode):
            action = agent.choose_action(state)
            next_state, reward, done = env.step(action)
            agent.update(state, action, reward, next_state, done)

            total_reward += reward
            steps += 1
            state = next_state

            if done:
                target_reward = getattr(env, "target_reward", TARGET_REWARD)
                enemy_reward = getattr(env, "enemy_reward", ENEMY_REWARD)
                reached_target = reward == target_reward
                hit_enemy = reward == enemy_reward
                break

        if epsilon_decay is not None:
            agent.epsilon = max(min_epsilon, agent.epsilon * epsilon_decay)

        results.append(
            TrainingEpisodeResult(
                episode=episode,
                total_reward=total_reward,
                steps=steps,
                reached_target=reached_target,
                hit_enemy=hit_enemy,
                epsilon_end=agent.epsilon,
            )
        )

    return results


def evaluate_agent(
    env: GridWorldEnv,
    agent: QLearningAgent,
    episodes: int = 100,
    max_steps_per_episode: int = 100,
) -> list[TrainingEpisodeResult]:
    """Evaluate the greedy policy without updating the agent."""

    if episodes < 1:
        raise ValueError("episodes must be at least 1")

    if max_steps_per_episode < 1:
        raise ValueError("max_steps_per_episode must be at least 1")

    original_epsilon = agent.epsilon
    agent.epsilon = 0.0
    results = []

    try:
        for episode in range(1, episodes + 1):
            state = env.reset()
            total_reward = 0.0
            steps = 0
            reached_target = False
            hit_enemy = False

            for _ in range(max_steps_per_episode):
                action = agent.choose_action(state)
                next_state, reward, done = env.step(action)

                total_reward += reward
                steps += 1
                state = next_state

                if done:
                    target_reward = getattr(env, "target_reward", TARGET_REWARD)
                    enemy_reward = getattr(env, "enemy_reward", ENEMY_REWARD)
                    reached_target = reward == target_reward
                    hit_enemy = reward == enemy_reward
                    break

            results.append(
                TrainingEpisodeResult(
                    episode=episode,
                    total_reward=total_reward,
                    steps=steps,
                    reached_target=reached_target,
                    hit_enemy=hit_enemy,
                    epsilon_end=agent.epsilon,
                )
            )
    finally:
        agent.epsilon = original_epsilon

    return results
