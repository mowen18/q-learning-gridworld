import pytest

from q_learning_gridworld.experiments import (
    ExperimentConfig,
    run_default_experiments,
    run_experiment,
    summarize_results,
)
from q_learning_gridworld.training import TrainingEpisodeResult
from scripts.run_experiments import curriculum_configs


def make_results():
    return [
        TrainingEpisodeResult(
            episode=1,
            total_reward=30.0,
            steps=3,
            reached_target=True,
            hit_enemy=False,
            epsilon_end=0.1,
        ),
        TrainingEpisodeResult(
            episode=2,
            total_reward=-300.0,
            steps=1,
            reached_target=False,
            hit_enemy=True,
            epsilon_end=0.1,
        ),
        TrainingEpisodeResult(
            episode=3,
            total_reward=-5.0,
            steps=5,
            reached_target=False,
            hit_enemy=False,
            epsilon_end=0.1,
        ),
    ]


def test_experiment_config_has_sensible_defaults():
    config = ExperimentConfig(name="test")

    assert config.name == "test"
    assert config.size == 7
    assert config.moving_target is False
    assert config.enemy_count == 2
    assert config.moving_enemies is True
    assert config.episodes == 1000
    assert config.max_steps_per_episode == 100
    assert config.learning_rate == 0.1
    assert config.discount_factor == 0.95
    assert config.epsilon == 0.1
    assert config.epsilon_decay is None
    assert config.min_epsilon == 0.01
    assert config.normal_reward == -1
    assert config.enemy_reward == -300
    assert config.target_reward == 30
    assert config.seed is None
    assert config.fixed_agent_position is None
    assert config.fixed_target_position is None
    assert config.fixed_enemy1_position is None
    assert config.fixed_enemy2_position is None


def test_summarize_results_returns_expected_keys():
    summary = summarize_results(make_results())

    assert set(summary) == {
        "episodes",
        "average_reward",
        "average_steps",
        "target_rate",
        "enemy_collision_rate",
    }


def test_summarize_results_computes_target_rate():
    summary = summarize_results(make_results())

    assert summary["target_rate"] == pytest.approx(1 / 3)


def test_summarize_results_computes_enemy_collision_rate():
    summary = summarize_results(make_results())

    assert summary["enemy_collision_rate"] == pytest.approx(1 / 3)


def test_run_experiment_returns_summary_dict():
    config = ExperimentConfig(
        name="quick",
        episodes=3,
        max_steps_per_episode=5,
        seed=2,
    )

    result = run_experiment(config)

    assert result["name"] == "quick"
    assert result["size"] == 7
    assert result["moving_target"] is False
    assert result["enemy_count"] == 2
    assert result["moving_enemies"] is True
    assert set(result["summary"]) == {
        "episodes",
        "average_reward",
        "average_steps",
        "target_rate",
        "enemy_collision_rate",
    }
    assert isinstance(result["q_table_size"], int)


def test_run_experiment_is_reproducible_with_same_seed():
    config = ExperimentConfig(
        name="reproducible",
        episodes=5,
        max_steps_per_episode=8,
        seed=3,
    )

    assert run_experiment(config) == run_experiment(config)


def test_run_experiment_passes_reward_fields_into_environment(monkeypatch):
    captured_kwargs = {}

    class FakeEnv:
        def __init__(self, **kwargs):
            captured_kwargs.update(kwargs)

    def fake_train_agent(env, agent, **kwargs):
        return [
            TrainingEpisodeResult(
                episode=1,
                total_reward=50.0,
                steps=1,
                reached_target=True,
                hit_enemy=False,
                epsilon_end=agent.epsilon,
            )
        ]

    monkeypatch.setattr("q_learning_gridworld.experiments.GridWorldEnv", FakeEnv)
    monkeypatch.setattr("q_learning_gridworld.experiments.train_agent", fake_train_agent)
    config = ExperimentConfig(
        name="custom_rewards",
        normal_reward=-0.1,
        enemy_reward=-50,
        target_reward=100,
    )

    run_experiment(config)

    assert captured_kwargs["normal_reward"] == -0.1
    assert captured_kwargs["enemy_reward"] == -50
    assert captured_kwargs["target_reward"] == 100


def test_experiment_config_stores_enemy_difficulty_fields():
    config = ExperimentConfig(
        name="difficulty",
        enemy_count=1,
        moving_enemies=False,
    )

    assert config.enemy_count == 1
    assert config.moving_enemies is False


def test_run_experiment_passes_enemy_difficulty_fields_into_environment(monkeypatch):
    captured_kwargs = {}

    class FakeEnv:
        def __init__(self, **kwargs):
            captured_kwargs.update(kwargs)

    def fake_train_agent(env, agent, **kwargs):
        return [
            TrainingEpisodeResult(
                episode=1,
                total_reward=50.0,
                steps=1,
                reached_target=True,
                hit_enemy=False,
                epsilon_end=agent.epsilon,
            )
        ]

    monkeypatch.setattr("q_learning_gridworld.experiments.GridWorldEnv", FakeEnv)
    monkeypatch.setattr("q_learning_gridworld.experiments.train_agent", fake_train_agent)
    config = ExperimentConfig(
        name="custom_difficulty",
        enemy_count=1,
        moving_enemies=False,
    )

    run_experiment(config)

    assert captured_kwargs["enemy_count"] == 1
    assert captured_kwargs["moving_enemies"] is False


def test_run_experiment_passes_fixed_positions_into_environment(monkeypatch):
    captured_kwargs = {}

    class FakeEnv:
        def __init__(self, **kwargs):
            captured_kwargs.update(kwargs)

    def fake_train_agent(env, agent, **kwargs):
        return [
            TrainingEpisodeResult(
                episode=1,
                total_reward=50.0,
                steps=1,
                reached_target=True,
                hit_enemy=False,
                epsilon_end=agent.epsilon,
            )
        ]

    monkeypatch.setattr("q_learning_gridworld.experiments.GridWorldEnv", FakeEnv)
    monkeypatch.setattr("q_learning_gridworld.experiments.train_agent", fake_train_agent)
    config = ExperimentConfig(
        name="fixed_positions",
        fixed_agent_position=(0, 0),
        fixed_target_position=(6, 6),
        fixed_enemy1_position=(2, 2),
        fixed_enemy2_position=(4, 4),
    )

    run_experiment(config)

    assert captured_kwargs["fixed_agent_position"] == (0, 0)
    assert captured_kwargs["fixed_target_position"] == (6, 6)
    assert captured_kwargs["fixed_enemy1_position"] == (2, 2)
    assert captured_kwargs["fixed_enemy2_position"] == (4, 4)


def test_curriculum_configs_include_fixed_two_stationary_enemies_in_order():
    configs = curriculum_configs()

    assert [config.name for config in configs] == [
        "target_only",
        "fixed_two_stationary_enemies",
        "one_stationary_enemy",
        "two_stationary_enemies",
        "two_moving_enemies",
        "moving_target_and_enemies",
    ]

    fixed_config = configs[1]
    assert fixed_config.enemy_count == 2
    assert fixed_config.moving_enemies is False
    assert fixed_config.fixed_enemy1_position == (2, 2)
    assert fixed_config.fixed_enemy2_position == (4, 4)


def test_run_default_experiments_returns_two_results():
    results = run_default_experiments()

    assert len(results) == 2


def test_default_experiments_include_stationary_and_moving_target_results():
    results = run_default_experiments()

    assert {result["moving_target"] for result in results} == {False, True}
    assert {result["name"] for result in results} == {
        "stationary_target",
        "moving_target",
    }
