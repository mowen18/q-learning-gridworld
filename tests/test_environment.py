import pytest

from q_learning_gridworld.environment import (
    INACTIVE_ENEMY_OFFSET,
    GridEntity,
    GridWorldEnv,
)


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


def test_enemy_count_zero_marks_both_enemy_offsets_inactive():
    env = GridWorldEnv(enemy_count=0, seed=20)
    env.agent = GridEntity(3, 3)
    env.target = GridEntity(4, 4)
    env.enemy1 = GridEntity(3, 3)
    env.enemy2 = GridEntity(2, 2)

    state = env.get_state()

    assert state[1] == INACTIVE_ENEMY_OFFSET
    assert state[2] == INACTIVE_ENEMY_OFFSET


def test_enemy_count_zero_prevents_enemy_collisions():
    env = GridWorldEnv(enemy_count=0, moving_enemies=False, seed=21)
    env.agent = GridEntity(1, 1)
    env.target = GridEntity(6, 6)
    env.enemy1 = GridEntity(1, 0)
    env.enemy2 = GridEntity(1, 0)

    _, reward, done = env.step(0)

    assert reward == -1
    assert done is False


def test_enemy_count_one_uses_enemy1_and_marks_enemy2_inactive():
    env = GridWorldEnv(enemy_count=1, seed=22)
    env.agent = GridEntity(3, 3)
    env.target = GridEntity(4, 4)
    env.enemy1 = GridEntity(1, 3)
    env.enemy2 = GridEntity(2, 3)

    state = env.get_state()

    assert state[1] == (2, 0)
    assert state[2] == INACTIVE_ENEMY_OFFSET


def test_enemy_count_two_uses_both_enemies():
    env = GridWorldEnv(enemy_count=2, seed=23)
    env.agent = GridEntity(3, 3)
    env.target = GridEntity(4, 4)
    env.enemy1 = GridEntity(1, 3)
    env.enemy2 = GridEntity(3, 1)

    state = env.get_state()

    assert state[1] == (2, 0)
    assert state[2] == (0, 2)


def test_environment_accepts_valid_fixed_positions():
    env = GridWorldEnv(
        size=7,
        fixed_agent_position=(0, 0),
        fixed_target_position=(6, 6),
        fixed_enemy1_position=(2, 2),
        fixed_enemy2_position=(4, 4),
        seed=26,
    )

    env.reset()

    assert (env.agent.x, env.agent.y) == (0, 0)
    assert (env.target.x, env.target.y) == (6, 6)
    assert (env.enemy1.x, env.enemy1.y) == (2, 2)
    assert (env.enemy2.x, env.enemy2.y) == (4, 4)


def test_reset_uses_fixed_enemy_positions_when_provided():
    env = GridWorldEnv(
        size=7,
        enemy_count=2,
        fixed_enemy1_position=(2, 2),
        fixed_enemy2_position=(4, 4),
        seed=27,
    )

    env.reset()

    assert (env.enemy1.x, env.enemy1.y) == (2, 2)
    assert (env.enemy2.x, env.enemy2.y) == (4, 4)


def test_fixed_stationary_enemies_remain_fixed_across_resets():
    env = GridWorldEnv(
        size=7,
        enemy_count=2,
        moving_enemies=False,
        fixed_enemy1_position=(2, 2),
        fixed_enemy2_position=(4, 4),
        seed=28,
    )

    for _ in range(5):
        env.reset()
        assert (env.enemy1.x, env.enemy1.y) == (2, 2)
        assert (env.enemy2.x, env.enemy2.y) == (4, 4)


def test_random_positions_avoid_fixed_active_positions_when_possible():
    env = GridWorldEnv(
        size=7,
        enemy_count=2,
        fixed_enemy1_position=(2, 2),
        fixed_enemy2_position=(4, 4),
        seed=29,
    )

    for _ in range(10):
        env.reset()
        active_positions = {
            (env.agent.x, env.agent.y),
            (env.target.x, env.target.y),
            (env.enemy1.x, env.enemy1.y),
            (env.enemy2.x, env.enemy2.y),
        }
        assert len(active_positions) == 4


def test_invalid_fixed_positions_raise_value_error():
    with pytest.raises(ValueError):
        GridWorldEnv(size=7, fixed_agent_position=(-1, 0))

    with pytest.raises(ValueError):
        GridWorldEnv(size=7, fixed_target_position=(0, 7))

    with pytest.raises(ValueError):
        GridWorldEnv(size=7, fixed_enemy1_position=(7, 0))

    with pytest.raises(ValueError):
        GridWorldEnv(size=7, fixed_enemy2_position=(0, -1))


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


def test_stationary_enemies_do_not_move_during_step():
    env = GridWorldEnv(enemy_count=2, moving_enemies=False, seed=24)
    env.agent = GridEntity(6, 6)
    env.target = GridEntity(0, 0)
    env.enemy1 = GridEntity(2, 2)
    env.enemy2 = GridEntity(3, 3)
    env._random_cardinal_delta = lambda: (1, 0)
    enemy_positions = ((env.enemy1.x, env.enemy1.y), (env.enemy2.x, env.enemy2.y))

    env.step(0)

    assert ((env.enemy1.x, env.enemy1.y), (env.enemy2.x, env.enemy2.y)) == (
        enemy_positions
    )


def test_moving_enemies_use_cardinal_movement():
    env = GridWorldEnv(enemy_count=2, moving_enemies=True, seed=25)
    env.agent = GridEntity(6, 6)
    env.target = GridEntity(0, 0)
    env.enemy1 = GridEntity(2, 2)
    env.enemy2 = GridEntity(3, 3)
    env._random_cardinal_delta = lambda: (1, 0)

    env.step(0)

    assert (env.enemy1.x, env.enemy1.y) == (3, 2)
    assert (env.enemy2.x, env.enemy2.y) == (4, 3)


def test_invalid_enemy_count_raises_value_error():
    with pytest.raises(ValueError):
        GridWorldEnv(enemy_count=-1)

    with pytest.raises(ValueError):
        GridWorldEnv(enemy_count=3)


def test_invalid_actions_raise_value_error():
    env = GridWorldEnv(seed=9)
    env.reset()

    with pytest.raises(ValueError):
        env.step(8)
