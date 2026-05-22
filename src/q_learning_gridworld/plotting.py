"""Helpers for writing experiment artifacts."""

from __future__ import annotations

import csv
import os
from pathlib import Path

from q_learning_gridworld.experiments import ExperimentConfig, summarize_results
from q_learning_gridworld.training import TrainingEpisodeResult


def rolling_average(values: list[float], window: int = 50) -> list[float]:
    """Return trailing rolling averages with a partial window at the start."""

    if window < 1:
        raise ValueError("window must be at least 1")

    averages = []
    for index in range(len(values)):
        start = max(0, index - window + 1)
        window_values = values[start : index + 1]
        averages.append(sum(window_values) / len(window_values))

    return averages


def rolling_rate(values: list[bool], window: int = 50) -> list[float]:
    """Return trailing rolling rates for boolean values."""

    return rolling_average([1.0 if value else 0.0 for value in values], window=window)


def summary_row(
    config: ExperimentConfig,
    results: list[TrainingEpisodeResult],
    q_table_size: int,
) -> dict[str, str | int | float | bool]:
    """Build one CSV-friendly experiment summary row."""

    summary = summarize_results(results)
    return {
        "name": config.name,
        "moving_target": config.moving_target,
        "episodes": summary["episodes"],
        "average_reward": summary["average_reward"],
        "average_steps": summary["average_steps"],
        "target_rate": summary["target_rate"],
        "enemy_collision_rate": summary["enemy_collision_rate"],
        "q_table_size": q_table_size,
    }


def write_summary_csv(
    rows: list[dict[str, str | int | float | bool]],
    output_path: Path,
) -> None:
    """Write experiment summary rows to CSV."""

    if not rows:
        raise ValueError("rows must not be empty")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())

    with output_path.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_curves(
    series_by_name: dict[str, list[float]],
    output_path: Path,
    ylabel: str,
) -> None:
    """Plot episode-indexed curves for each experiment series."""

    os.environ.setdefault("MPLCONFIGDIR", str(output_path.parent / ".matplotlib"))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))
    for name, values in series_by_name.items():
        episodes = list(range(1, len(values) + 1))
        plt.plot(episodes, values, label=name)

    plt.xlabel("Episode")
    plt.ylabel(ylabel)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
