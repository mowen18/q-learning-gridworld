import pytest

from q_learning_gridworld.environment import GridEntity, GridWorldEnv


def test_grid_entity_stores_coordinates():
    entity = GridEntity(x=2, y=3)

    assert entity.x == 2
    assert entity.y == 3


def test_reset_returns_valid_state_tuple():
    env = GridWorldEnv(seed=1)

    state = env.reset()

    assert isinstance(state, tuple)
    assert len(state) == 3
    assert all(isinstance(offset, tuple) for offset in state)
    assert all(len(offset) == 2 for offset in state)


def test_step_returns_next_state_reward_done():
    env = GridWorldEnv(seed=2)
    env.reset()

    next_state, reward, done = env.step(0)

    assert isinstance(next_state, tuple)
    assert isinstance(reward, int)
    assert isinstance(done, bool)


def test_entities_stay_within_bounds_after_movement():
    env = GridWorldEnv(size=3, moving_target=True, seed=3)
    env.reset()

    for _ in range(25):
        env.step(env.rng.choice(range(8)))

    for entity in [env.agent, env.target, env.enemy1, env.enemy2]:
        assert 0 <= entity.x < env.size
        assert 0 <= entity.y < env.size


def test_agent_reaching_target_gives_reward_and_done():
    env = GridWorldEnv(seed=4)
    env.agent = GridEntity(1, 1)
    env.target = GridEntity(1, 0)
    env.enemy1 = GridEntity(6, 6)
    env.enemy2 = GridEntity(5, 6)

    _, reward, done = env.step(0)

    assert reward == 30
    assert done is True


def test_agent_reaching_target_uses_custom_target_reward():
    env = GridWorldEnv(seed=4, target_reward=75)
    env.agent = GridEntity(1, 1)
    env.target = GridEntity(1, 0)
    env.enemy1 = GridEntity(6, 6)
    env.enemy2 = GridEntity(5, 6)
    env._random_cardinal_delta = lambda: (0, 0)

    _, reward, done = env.step(0)

    assert reward == 75
    assert done is True


def test_agent_colliding_with_enemy_gives_penalty_and_done():
    env = GridWorldEnv(seed=5)
    env.agent = GridEntity(1, 1)
    env.target = GridEntity(6, 6)
    env.enemy1 = GridEntity(1, 0)
    env.enemy2 = GridEntity(5, 6)
    env._random_cardinal_delta = lambda: (0, -1)

    _, reward, done = env.step(0)

    assert reward == -300
    assert done is True


def test_agent_colliding_with_enemy_uses_custom_enemy_reward():
    env = GridWorldEnv(seed=5, enemy_reward=-125)
    env.agent = GridEntity(1, 1)
    env.target = GridEntity(6, 6)
    env.enemy1 = GridEntity(1, 0)
    env.enemy2 = GridEntity(5, 6)
    env._random_cardinal_delta = lambda: (0, -1)

    _, reward, done = env.step(0)

    assert reward == -125
    assert done is True


def test_normal_non_terminal_move_gives_penalty_and_not_done():
    env = GridWorldEnv(seed=6)
    env.agent = GridEntity(3, 3)
    env.target = GridEntity(6, 6)
    env.enemy1 = GridEntity(0, 0)
    env.enemy2 = GridEntity(0, 6)

    _, reward, done = env.step(0)

    assert reward == -1
    assert done is False


def test_normal_non_terminal_move_uses_custom_normal_reward():
    env = GridWorldEnv(seed=6, normal_reward=-0.25)
    env.agent = GridEntity(3, 3)
    env.target = GridEntity(6, 6)
    env.enemy1 = GridEntity(0, 0)
    env.enemy2 = GridEntity(0, 6)
    env._random_cardinal_delta = lambda: (0, 0)

    _, reward, done = env.step(0)

    assert reward == -0.25
    assert done is False


def test_stationary_target_does_not_move_during_step():
    env = GridWorldEnv(moving_target=False, seed=7)
    env.agent = GridEntity(3, 3)
    env.target = GridEntity(4, 4)
    env.enemy1 = GridEntity(0, 0)
    env.enemy2 = GridEntity(0, 6)
    target_position = (env.target.x, env.target.y)

    env.step(0)

    assert (env.target.x, env.target.y) == target_position


def test_moving_target_uses_cardinal_movement():
    env = GridWorldEnv(size=7, moving_target=True, seed=8)
    env.agent = GridEntity(3, 3)
    env.target = GridEntity(4, 4)
    env.enemy1 = GridEntity(0, 0)
    env.enemy2 = GridEntity(0, 6)
    target_position = (env.target.x, env.target.y)

    env.step(0)

    dx = abs(env.target.x - target_position[0])
    dy = abs(env.target.y - target_position[1])
    assert (dx, dy) in {(1, 0), (0, 1)}


def test_invalid_actions_raise_value_error():
    env = GridWorldEnv(seed=9)
    env.reset()

    with pytest.raises(ValueError):
        env.step(8)
