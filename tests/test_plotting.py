import csv

import pytest

from q_learning_gridworld.experiments import ExperimentConfig
from q_learning_gridworld.plotting import (
    plot_curves,
    rolling_average,
    rolling_rate,
    summary_row,
    write_summary_csv,
)
from q_learning_gridworld.training import TrainingEpisodeResult


def make_results():
    return [
        TrainingEpisodeResult(1, 10.0, 1, True, False, 0.8),
        TrainingEpisodeResult(2, -5.0, 3, False, False, 0.6),
        TrainingEpisodeResult(3, -300.0, 1, False, True, 0.4),
    ]


def test_rolling_average_uses_partial_window_at_start():
    assert rolling_average([1.0, 3.0, 5.0], window=2) == [1.0, 2.0, 4.0]


def test_rolling_average_can_drop_partial_window():
    assert rolling_average([1.0, 3.0, 5.0], window=2, drop_partial=True) == [
        2.0,
        4.0,
    ]


def test_rolling_rate_computes_boolean_rate():
    assert rolling_rate([True, False, True], window=2) == [1.0, 0.5, 0.5]


def test_rolling_rate_can_drop_partial_window():
    assert rolling_rate([True, False, True], window=2, drop_partial=True) == [
        0.5,
        0.5,
    ]


def test_rolling_helpers_validate_window():
    with pytest.raises(ValueError):
        rolling_average([1.0], window=0)


def test_summary_row_contains_expected_fields():
    config = ExperimentConfig(
        name="stationary_target",
        size=9,
        moving_target=True,
        enemy_count=1,
        moving_enemies=False,
        fixed_enemy1_position=(2, 2),
        fixed_enemy2_position=(4, 4),
        normal_reward=-0.1,
        enemy_reward=-50,
        target_reward=100,
        seed=1,
    )

    row = summary_row(config, make_results(), q_table_size=12)

    assert row["name"] == "stationary_target"
    assert row["size"] == 9
    assert row["moving_target"] is True
    assert row["enemy_count"] == 1
    assert row["moving_enemies"] is False
    assert row["fixed_agent_position"] == ""
    assert row["fixed_target_position"] == ""
    assert row["fixed_enemy1_position"] == "(2, 2)"
    assert row["fixed_enemy2_position"] == "(4, 4)"
    assert row["normal_reward"] == -0.1
    assert row["enemy_reward"] == -50
    assert row["target_reward"] == 100
    assert row["episodes"] == 3
    assert row["final_epsilon"] == 0.4
    assert row["q_table_size"] == 12


def test_write_summary_csv_writes_rows(tmp_path):
    output_path = tmp_path / "summary.csv"
    rows = [
        summary_row(ExperimentConfig(name="one"), make_results(), q_table_size=5),
        summary_row(
            ExperimentConfig(name="two", moving_target=True),
            make_results(),
            q_table_size=6,
        ),
    ]

    write_summary_csv(rows, output_path)

    with output_path.open(newline="") as csv_file:
        written_rows = list(csv.DictReader(csv_file))

    assert output_path.exists()
    assert len(written_rows) == 2
    assert written_rows[0]["name"] == "one"


def test_write_summary_csv_requires_rows(tmp_path):
    with pytest.raises(ValueError):
        write_summary_csv([], tmp_path / "summary.csv")


def test_plot_curves_creates_file(tmp_path):
    output_path = tmp_path / "curve.png"

    plot_curves({"stationary_target": [1.0, 2.0, 3.0]}, output_path, "Reward")

    assert output_path.exists()
    assert output_path.stat().st_size > 0


def test_plot_curves_creates_epsilon_file(tmp_path):
    output_path = tmp_path / "epsilon_curve.png"

    plot_curves({"stationary_target": [1.0, 0.5, 0.25]}, output_path, "Epsilon")

    assert output_path.exists()
    assert output_path.stat().st_size > 0
