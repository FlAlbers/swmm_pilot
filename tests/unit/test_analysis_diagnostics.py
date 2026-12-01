from __future__ import annotations

"""Unit tests for diagnostics dataset loading and plotting."""

import csv

import pytest

from swmm_pilot.diagnostics import (
    load_episode_steps,
    load_run_dataset,
    load_run_datasets,
    plot_metric_by_episode,
    plot_metric_bars,
    plot_metric_violins,
    summarize_datasets,
    write_diagnostic_plots,
)


def _write_csv(path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_direct_executor_run(root, *, reward_offset: float = 0.0) -> None:
    rows = [
        {
            "episode_id": "eval_20001019_000",
            "event_id": "eval_20001019_000",
            "status": "completed",
            "reward": -10.0 + reward_offset,
            "steps": 2,
            "step_log_path": str(root / "jobs" / "eval_20001019_000" / "episode_steps.csv"),
        },
        {
            "episode_id": "eval_20001025_001",
            "event_id": "eval_20001025_001",
            "status": "completed",
            "reward": -6.0 + reward_offset,
            "steps": 2,
            "step_log_path": str(root / "jobs" / "eval_20001025_001" / "episode_steps.csv"),
        },
    ]
    _write_csv(root / "aggregate" / "episode_summaries.csv", rows)
    for row in rows:
        _write_csv(
            root / "jobs" / row["episode_id"] / "episode_steps.csv",
            [
                {"step": 0, "reward": -1.0 + reward_offset, "weighted_cso_flood_volume_delta": 2.0},
                {"step": 1, "reward": -2.0 + reward_offset, "weighted_cso_flood_volume_delta": 3.0},
            ],
        )


def test_load_run_dataset_normalizes_direct_executor_summary(runtime_tmp_dir) -> None:
    run_dir = runtime_tmp_dir / "runs" / "baseline"
    _write_direct_executor_run(run_dir)

    dataset = load_run_dataset(run_dir, label="zero baseline")

    assert dataset.label == "zero baseline"
    assert dataset.episode_count == 2
    assert dataset.numeric_values("episode_reward") == [-10.0, -6.0]
    assert dataset.numeric_values("episode_steps") == [2.0, 2.0]
    assert dataset.metric_mean("episode_reward") == pytest.approx(-8.0)


def test_load_episode_steps_finds_event_step_log(runtime_tmp_dir) -> None:
    run_dir = runtime_tmp_dir / "runs" / "model"
    _write_direct_executor_run(run_dir, reward_offset=4.0)
    dataset = load_run_dataset(run_dir)

    series = load_episode_steps(dataset, "eval_20001019_000")

    assert series.dataset_label == "model"
    assert series.numeric_values("reward") == [3.0, 2.0]
    assert series.numeric_values("weighted_cso_flood_volume_delta") == [2.0, 3.0]


def test_load_run_datasets_requires_matching_labels(runtime_tmp_dir) -> None:
    with pytest.raises(ValueError, match="labels"):
        load_run_datasets([runtime_tmp_dir / "a", runtime_tmp_dir / "b"], labels=["a"])


def test_summarize_datasets_builds_run_level_metric_table(runtime_tmp_dir) -> None:
    run_dir = runtime_tmp_dir / "runs" / "baseline"
    _write_direct_executor_run(run_dir)
    dataset = load_run_dataset(run_dir, label="zero")

    rows = summarize_datasets([dataset], metrics=("episode_reward", "episode_steps"))

    assert rows[0]["dataset"] == "zero"
    assert rows[0]["metric"] == "episode_reward"
    assert rows[0]["count"] == 2
    assert rows[0]["mean"] == pytest.approx(-8.0)
    assert rows[0]["median"] == pytest.approx(-8.0)


def test_diagnostic_plots_write_pngs(runtime_tmp_dir) -> None:
    matplotlib = pytest.importorskip("matplotlib")
    assert matplotlib is not None
    baseline_dir = runtime_tmp_dir / "runs" / "baseline"
    model_dir = runtime_tmp_dir / "runs" / "model"
    _write_direct_executor_run(baseline_dir)
    _write_direct_executor_run(model_dir, reward_offset=4.0)
    datasets = load_run_datasets([baseline_dir, model_dir], labels=["zero", "ppo"])

    bar_path = plot_metric_bars(
        datasets,
        "episode_reward",
        output_path=runtime_tmp_dir / "plots" / "bars.png",
    )
    violin_path = plot_metric_violins(
        datasets,
        "episode_reward",
        output_path=runtime_tmp_dir / "plots" / "violins.png",
    )
    episode_path = plot_metric_by_episode(
        datasets,
        "episode_reward",
        output_path=runtime_tmp_dir / "plots" / "episodes.png",
    )
    bundle_paths = write_diagnostic_plots(
        datasets,
        runtime_tmp_dir / "bundle",
        metrics=("episode_reward",),
        event_ids=("eval_20001019_000",),
        step_metrics=("reward",),
    )

    assert bar_path.exists()
    assert violin_path.exists()
    assert episode_path.exists()
    assert len(bundle_paths) == 5
    assert all(path.exists() for path in bundle_paths)
    assert (runtime_tmp_dir / "bundle" / "metric_summary.csv").exists()
