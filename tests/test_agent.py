import pytest

from q_learning_gridworld.agent import QLearningAgent


STATE = ((0, 0), (1, 1), (2, 2))
NEXT_STATE = ((1, 0), (2, 1), (3, 2))


def test_new_state_action_q_values_default_to_zero():
    agent = QLearningAgent(actions=[0, 1, 2], seed=1)

    assert agent.get_q_value(STATE, 0) == 0.0


def test_set_q_value_and_get_q_value_work():
    agent = QLearningAgent(actions=[0, 1, 2], seed=2)

    agent.set_q_value(STATE, 1, 12.5)

    assert agent.get_q_value(STATE, 1) == 12.5


def test_best_action_returns_highest_value_action():
    agent = QLearningAgent(actions=[0, 1, 2], seed=3)
    agent.set_q_value(STATE, 0, 1.0)
    agent.set_q_value(STATE, 1, 5.0)
    agent.set_q_value(STATE, 2, 3.0)

    assert agent.best_action(STATE) == 1


def test_best_action_handles_ties_reproducibly_with_seed():
    first_agent = QLearningAgent(actions=[0, 1, 2], seed=4)
    second_agent = QLearningAgent(actions=[0, 1, 2], seed=4)

    for agent in [first_agent, second_agent]:
        agent.set_q_value(STATE, 0, 2.0)
        agent.set_q_value(STATE, 1, 2.0)
        agent.set_q_value(STATE, 2, 1.0)

    first_choices = [first_agent.best_action(STATE) for _ in range(8)]
    second_choices = [second_agent.best_action(STATE) for _ in range(8)]

    assert first_choices == second_choices
    assert set(first_choices).issubset({0, 1})


def test_choose_action_with_zero_epsilon_chooses_best_known_action():
    agent = QLearningAgent(actions=[0, 1, 2], epsilon=0.0, seed=5)
    agent.set_q_value(STATE, 0, 1.0)
    agent.set_q_value(STATE, 1, 9.0)
    agent.set_q_value(STATE, 2, 4.0)

    assert agent.choose_action(STATE) == 1


def test_choose_action_with_full_epsilon_chooses_valid_random_actions():
    agent = QLearningAgent(actions=[0, 1, 2], epsilon=1.0, seed=6)

    choices = [agent.choose_action(STATE) for _ in range(20)]

    assert all(choice in agent.actions for choice in choices)


def test_update_changes_q_value_in_expected_direction_for_non_terminal_state():
    agent = QLearningAgent(
        actions=[0, 1],
        learning_rate=0.5,
        discount_factor=0.9,
        seed=7,
    )
    agent.set_q_value(NEXT_STATE, 1, 10.0)

    new_q = agent.update(STATE, 0, reward=-1, next_state=NEXT_STATE, done=False)

    assert new_q == pytest.approx(4.0)
    assert agent.get_q_value(STATE, 0) == pytest.approx(4.0)


def test_update_uses_only_immediate_reward_when_done():
    agent = QLearningAgent(
        actions=[0, 1],
        learning_rate=0.5,
        discount_factor=0.9,
        seed=8,
    )
    agent.set_q_value(STATE, 0, 10.0)
    agent.set_q_value(NEXT_STATE, 1, 100.0)

    new_q = agent.update(STATE, 0, reward=30, next_state=NEXT_STATE, done=True)

    assert new_q == pytest.approx(20.0)


def test_q_table_stores_entries_for_visited_states():
    agent = QLearningAgent(actions=[0, 1], seed=9)

    agent.update(STATE, 1, reward=-1, next_state=NEXT_STATE, done=False)

    assert STATE in agent.q_table
    assert 1 in agent.q_table[STATE]


def test_invalid_actions_raise_value_error():
    agent = QLearningAgent(actions=[0, 1], seed=10)

    with pytest.raises(ValueError):
        agent.get_q_value(STATE, 99)
