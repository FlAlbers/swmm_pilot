from __future__ import annotations

"""Unit tests for generic episode step/summary CSV logging.

These tests focus on the logger's file outputs and summary aggregation rules
without involving a live SWMM environment.
"""

import csv

import pytest

from swmm_pilot.logging.episode_logger import EpisodeLogger


def test_episode_logger_writes_step_and_summary_logs(tmp_path) -> None:
    # Step and summary logs should preserve declared fields and aggregate episode metrics.
    # Exercise both logger outputs together:
    # step CSV should only contain declared columns, while the episode summary
    # should still aggregate sums, maxima, and "last value" fields like event_id.
    step_log = tmp_path / "steps.csv"
    summary_log = tmp_path / "summary.csv"

    logger = EpisodeLogger(
        step_log_path=str(step_log),
        summary_log_path=str(summary_log),
        extra_step_fields=["flood_vol_total", "max_depth"],
        obs_labels=["node_depth:J1", "act_setting:V1"],
        sum_fields=["flood_vol_total"],
        max_fields=["max_depth"],
        last_fields=["event_id"],
        summary_meta={"seed": 123},
    )
    logger.start()
    logger.log_step(
        step=0,
        swmm_time="2024-01-01T00:00:00",
        raw_action=[1],
        decoded_action=[0.5],
        obs=[1.2, 0.5],
        reward=-2.0,
        terminated=False,
        truncated=False,
        extra={"flood_vol_total": 3.0, "max_depth": 1.2, "event_id": "storm-a"},
    )
    logger.log_step(
        step=1,
        swmm_time="2024-01-01T00:05:00",
        raw_action=[0],
        decoded_action=[0.2],
        obs=[1.8, 0.2],
        reward=-1.0,
        terminated=True,
        truncated=False,
        extra={"flood_vol_total": 4.0, "max_depth": 1.8, "event_id": "storm-a"},
    )
    logger.finalize()

    with step_log.open(newline="", encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    assert len(rows) == 2
    assert rows[0]["obs_node_depth:J1"] == "1.2"
    assert rows[0]["raw_action"] == "[1]"
    assert rows[0]["decoded_action"] == "[0.5]"
    assert rows[1]["reward"] == "-1.0"

    with summary_log.open(newline="", encoding="utf-8") as fp:
        summary_rows = list(csv.DictReader(fp))
    assert len(summary_rows) == 1
    summary = summary_rows[0]
    assert summary["episode_steps"] == "2"
    assert summary["episode_reward"] == "-3.0"
    assert summary["flood_vol_total"] == "7.0"
    assert summary["max_depth"] == "1.8"
    assert summary["event_id"] == "storm-a"
    assert summary["seed"] == "123"
    assert "max_flooding" not in summary


def test_episode_logger_creates_parent_dirs_and_finalize_is_idempotent(tmp_path) -> None:
    step_log = tmp_path / "nested" / "steps.csv"
    summary_log = tmp_path / "nested" / "summary.csv"

    logger = EpisodeLogger(
        step_log_path=str(step_log),
        summary_log_path=str(summary_log),
        summary_meta={"event_id": "storm-a"},
    )
    logger.start()
    logger.log_step(
        step=0,
        swmm_time="2024-01-01T00:00:00",
        raw_action=[1],
        decoded_action=[0.5],
        obs=[1.2],
        reward=-2.0,
        terminated=True,
        truncated=False,
    )

    logger.finalize()
    logger.close()

    with summary_log.open(newline="", encoding="utf-8") as fp:
        summary_rows = list(csv.DictReader(fp))
    assert len(summary_rows) == 1


def test_episode_logger_is_single_use(tmp_path) -> None:
    logger = EpisodeLogger(
        step_log_path=str(tmp_path / "steps.csv"),
        summary_log_path=str(tmp_path / "summary.csv"),
    )
    logger.start()
    logger.log_step(
        step=0,
        swmm_time="2024-01-01T00:00:00",
        raw_action=[1],
        decoded_action=[0.5],
        obs=[1.2],
        reward=-2.0,
        terminated=True,
        truncated=False,
    )
    logger.finalize()

    with pytest.raises(RuntimeError, match="single-use"):
        logger.start()
