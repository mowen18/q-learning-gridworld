import pytest
from copy import deepcopy

from q_learning_gridworld.agent import QLearningAgent
from q_learning_gridworld.environment import (
    AGENT_ACTIONS,
    ENEMY_REWARD,
    TARGET_REWARD,
    GridWorldEnv,
)
from q_learning_gridworld.training import (
    TrainingEpisodeResult,
    evaluate_agent,
    train_agent,
)


class OneStepEnv:
    def __init__(
        self,
        reward,
        done=True,
        target_reward=TARGET_REWARD,
        enemy_reward=ENEMY_REWARD,
    ):
        self.reward = reward
        self.done = done
        self.target_reward = target_reward
        self.enemy_reward = enemy_reward
        self.step_count = 0

    def reset(self):
        self.step_count = 0
        return ((0, 0), (1, 1), (2, 2))

    def step(self, action):
        self.step_count += 1
        return ((1, 0), (1, 1), (2, 2)), self.reward, self.done


def make_agent(seed=1):
    return QLearningAgent(actions=AGENT_ACTIONS.keys(), epsilon=0.0, seed=seed)


def test_train_agent_returns_one_result_per_episode():
    env = GridWorldEnv(seed=1)
    agent = make_agent(seed=1)

    results = train_agent(env, agent, episodes=5, max_steps_per_episode=3)

    assert len(results) == 5


def test_each_result_has_episode_metrics():
    env = GridWorldEnv(seed=2)
    agent = make_agent(seed=2)

    result = train_agent(env, agent, episodes=1, max_steps_per_episode=3)[0]

    assert isinstance(result, TrainingEpisodeResult)
    assert result.episode == 1
    assert isinstance(result.total_reward, float)
    assert isinstance(result.steps, int)
    assert isinstance(result.reached_target, bool)
    assert isinstance(result.hit_enemy, bool)
    assert isinstance(result.epsilon_end, float)


def test_steps_never_exceed_max_steps_per_episode():
    env = GridWorldEnv(seed=3)
    agent = make_agent(seed=3)

    results = train_agent(env, agent, episodes=10, max_steps_per_episode=2)

    assert all(result.steps <= 2 for result in results)


def test_training_updates_agent_q_table():
    env = GridWorldEnv(seed=4)
    agent = make_agent(seed=4)

    train_agent(env, agent, episodes=3, max_steps_per_episode=5)

    assert agent.q_table


def test_training_stops_early_when_done_is_true():
    env = OneStepEnv(reward=TARGET_REWARD, done=True)
    agent = make_agent(seed=5)

    result = train_agent(env, agent, episodes=1, max_steps_per_episode=10)[0]

    assert result.steps == 1


def test_reached_target_is_true_for_target_reward():
    env = OneStepEnv(reward=TARGET_REWARD, done=True)
    agent = make_agent(seed=6)

    result = train_agent(env, agent, episodes=1, max_steps_per_episode=10)[0]

    assert result.reached_target is True
    assert result.hit_enemy is False


def test_hit_enemy_is_true_for_enemy_reward():
    env = OneStepEnv(reward=ENEMY_REWARD, done=True)
    agent = make_agent(seed=7)

    result = train_agent(env, agent, episodes=1, max_steps_per_episode=10)[0]

    assert result.hit_enemy is True
    assert result.reached_target is False


def test_reached_target_uses_custom_environment_target_reward():
    env = OneStepEnv(reward=75, done=True, target_reward=75, enemy_reward=-125)
    agent = make_agent(seed=14)

    result = train_agent(env, agent, episodes=1, max_steps_per_episode=10)[0]

    assert result.reached_target is True
    assert result.hit_enemy is False


def test_hit_enemy_uses_custom_environment_enemy_reward():
    env = OneStepEnv(reward=-125, done=True, target_reward=75, enemy_reward=-125)
    agent = make_agent(seed=15)

    result = train_agent(env, agent, episodes=1, max_steps_per_episode=10)[0]

    assert result.hit_enemy is True
    assert result.reached_target is False


def test_train_agent_works_with_stationary_target():
    env = GridWorldEnv(moving_target=False, seed=8)
    agent = make_agent(seed=8)

    results = train_agent(env, agent, episodes=2, max_steps_per_episode=3)

    assert len(results) == 2


def test_train_agent_works_with_moving_target():
    env = GridWorldEnv(moving_target=True, seed=9)
    agent = make_agent(seed=9)

    results = train_agent(env, agent, episodes=2, max_steps_per_episode=3)

    assert len(results) == 2


def test_invalid_episode_or_step_values_raise_value_error():
    env = GridWorldEnv(seed=10)
    agent = make_agent(seed=10)

    with pytest.raises(ValueError):
        train_agent(env, agent, episodes=0)

    with pytest.raises(ValueError):
        train_agent(env, agent, max_steps_per_episode=0)


def test_epsilon_decays_after_training_episodes():
    env = OneStepEnv(reward=TARGET_REWARD, done=True)
    agent = QLearningAgent(actions=AGENT_ACTIONS.keys(), epsilon=1.0, seed=11)

    results = train_agent(
        env,
        agent,
        episodes=3,
        max_steps_per_episode=10,
        epsilon_decay=0.5,
        min_epsilon=0.1,
    )

    assert [result.epsilon_end for result in results] == [0.5, 0.25, 0.125]
    assert agent.epsilon == pytest.approx(0.125)


def test_epsilon_does_not_go_below_min_epsilon():
    env = OneStepEnv(reward=TARGET_REWARD, done=True)
    agent = QLearningAgent(actions=AGENT_ACTIONS.keys(), epsilon=0.2, seed=12)

    results = train_agent(
        env,
        agent,
        episodes=3,
        max_steps_per_episode=10,
        epsilon_decay=0.5,
        min_epsilon=0.1,
    )

    assert [result.epsilon_end for result in results] == [0.1, 0.1, 0.1]
    assert agent.epsilon == pytest.approx(0.1)


def test_epsilon_remains_unchanged_without_decay():
    env = OneStepEnv(reward=TARGET_REWARD, done=True)
    agent = QLearningAgent(actions=AGENT_ACTIONS.keys(), epsilon=0.7, seed=13)

    results = train_agent(env, agent, episodes=2, max_steps_per_episode=10)

    assert [result.epsilon_end for result in results] == [0.7, 0.7]
    assert agent.epsilon == pytest.approx(0.7)


def test_evaluate_agent_does_not_update_q_table():
    env = OneStepEnv(reward=TARGET_REWARD, done=True)
    agent = make_agent(seed=16)
    agent.set_q_value(((0, 0), (1, 1), (2, 2)), 0, 1.25)
    original_q_table = deepcopy(agent.q_table)

    evaluate_agent(env, agent, episodes=3, max_steps_per_episode=5)

    assert agent.q_table == original_q_table


def test_evaluate_agent_temporarily_uses_zero_epsilon_and_restores_original():
    env = OneStepEnv(reward=TARGET_REWARD, done=True)
    agent = QLearningAgent(actions=AGENT_ACTIONS.keys(), epsilon=0.7, seed=17)
    epsilons_seen = []
    original_choose_action = agent.choose_action

    def record_epsilon(state):
        epsilons_seen.append(agent.epsilon)
        return original_choose_action(state)

    agent.choose_action = record_epsilon

    results = evaluate_agent(env, agent, episodes=2, max_steps_per_episode=5)

    assert epsilons_seen == [0.0, 0.0]
    assert [result.epsilon_end for result in results] == [0.0, 0.0]
    assert agent.epsilon == pytest.approx(0.7)
