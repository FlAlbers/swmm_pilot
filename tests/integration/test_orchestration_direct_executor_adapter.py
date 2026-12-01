from __future__ import annotations

"""Integration tests for the direct executor backend.

These tests cover single-process and multiprocessing execution, output layout,
and per-event artifact isolation through the public orchestration API.
"""

import csv
from dataclasses import replace
import json
from pathlib import Path

import pytest

from swmm_pilot.env.swmm_gym import ControlSpec
from swmm_pilot.orchestration import (
    DirectExecutorAdapter,
    EventSpec,
    RunSpec,
    SchedulerContext,
    build_execution_unit,
    materialize_event,
)


def _base_env_config() -> dict:
    return {
        "observation_spec": [
            "node.ST_ORIFICE.depth",
            "node.ST_ORIFICE.flood_vol_delta",
            "link.OR_SETTING.flow",
            "system.rainfall",
            "system.flood_vol_delta",
            "system.time_sin",
            "system.time_cos",
        ],
        "control_specs": [
            ControlSpec(
                asset_type="orifice",
                target_name="OR_SETTING",
                control_field="setting",
                action_mode="continuous",
                bounds=(0.0, 1.0),
            )
        ],
        "control_interval_sec": 300,
        "max_steps": 2,
    }


def _resolve_units(spec: RunSpec, swmm_test_inp: Path, base_dir: Path, event_ids: list[str]) -> list:
    scheduler_context = SchedulerContext.local_default(hostname="test-host")
    units = []
    for index, event_id in enumerate(event_ids):
        resolved = materialize_event(
            EventSpec(event_id=event_id, base_input_file=swmm_test_inp, metadata={"seed": index + 1}),
            spec,
            base_dir / spec.experiment_id,
        )
        units.append(build_execution_unit(resolved, spec, scheduler_context, run_id=spec.experiment_id))
    return units


@pytest.mark.integration
def test_direct_executor_adapter_single_writes_expected_outputs(swmm_test_inp: Path, tmp_path: Path, capsys) -> None:
    # Single-process direct execution should produce the expected run and episode artifacts.
    spec = RunSpec(
        experiment_id="execution_single_test",
        events=[],
        env_config=_base_env_config(),
        backend="direct_executor",
        backend_config={
            "output_root": str(tmp_path),
            "mode": "single",
            "policy": "zero",
            "show_progress": True,
        },
    )
    units = _resolve_units(spec, swmm_test_inp, tmp_path, ["episode_001"])

    result = DirectExecutorAdapter().execute(
        spec=spec,
        run_id="execution_single_test",
        scheduler_context=SchedulerContext.local_default(hostname="test-host"),
        execution_units=units,
    )

    assert result.backend_name == "direct_executor"
    run_result = result.raw_result
    run_dir = Path(run_result.run_dir)
    assert run_dir.exists()
    assert Path(run_result.manifest_path).exists()
    assert Path(run_result.config_path).exists()
    assert Path(run_result.aggregate_csv_path).exists()
    assert Path(run_result.aggregate_metrics_path).exists()
    assert len(run_result.results) == 1
    assert "[1/1] episode_001: completed" in capsys.readouterr().out

    episode_result = run_result.results[0]
    assert episode_result.status == "completed"
    assert episode_result.output_dir.endswith("episode_001")
    assert Path(episode_result.step_log_path).exists()
    assert Path(episode_result.summary_log_path).exists()
    assert Path(episode_result.env_artifact_dir).exists()

    env_artifact_dir = Path(episode_result.env_artifact_dir)
    assert len(list(env_artifact_dir.glob("*.csv"))) >= 1
    assert len(list(env_artifact_dir.glob("*.npz"))) == 1
    assert len(list(env_artifact_dir.glob("*.inp"))) >= 1

    with Path(episode_result.step_log_path).open(newline="", encoding="utf-8") as fp:
        step_rows = list(csv.DictReader(fp))
    assert len(step_rows) == 2
    assert "raw_action" in step_rows[0]
    assert "decoded_action" in step_rows[0]

    env_csv_files = [
        path
        for path in env_artifact_dir.glob("*.csv")
        if path.name not in {"episode_steps.csv", "episode_summary.csv"}
    ]
    assert len(env_csv_files) == 1
    with env_csv_files[0].open(newline="", encoding="utf-8") as fp:
        env_rows = list(csv.DictReader(fp))
    assert len(env_rows) == 2

    summary_payload = json.loads(Path(episode_result.output_dir, "summary.json").read_text(encoding="utf-8"))
    assert summary_payload["run_id"] == "execution_single_test"
    assert summary_payload["status"] == "completed"

    with Path(run_result.aggregate_csv_path).open(newline="", encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    assert len(rows) == 1
    assert rows[0]["episode_id"] == "episode_001"


@pytest.mark.integration
def test_direct_executor_adapter_multiprocess_writes_isolated_outputs(swmm_test_inp: Path, tmp_path: Path, capsys) -> None:
    # Multiprocessing direct execution should isolate outputs for each resolved event.
    spec = RunSpec(
        experiment_id="execution_mp_test",
        events=[],
        env_config=_base_env_config(),
        backend="direct_executor",
        backend_config={
            "output_root": str(tmp_path),
            "mode": "multiprocess",
            "policy": "zero",
            "num_workers": 2,
            "show_progress": True,
        },
    )
    units = _resolve_units(spec, swmm_test_inp, tmp_path, ["episode_001", "episode_002"])
    units = [
        replace(unit, event_metadata={**unit.event_metadata, "payload": "x" * (96 * 1024)})
        for unit in units
    ]

    result = DirectExecutorAdapter().execute(
        spec=spec,
        run_id="execution_mp_test",
        scheduler_context=SchedulerContext.local_default(hostname="test-host"),
        execution_units=units,
    )

    run_result = result.raw_result
    assert len(run_result.results) == 2
    assert all(item.status == "completed" for item in run_result.results)
    assert {item.episode_id for item in run_result.results} == {"episode_001", "episode_002"}
    progress = capsys.readouterr().out
    assert "running 2 events with 2 workers" in progress
    assert "[1/2]" in progress and "[2/2]" in progress

    with Path(run_result.aggregate_csv_path).open(newline="", encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    assert len(rows) == 2

    aggregate_metrics = json.loads(Path(run_result.aggregate_metrics_path).read_text(encoding="utf-8"))
    assert aggregate_metrics["episodes_total"] == 2
    assert aggregate_metrics["episodes_failed"] == 0

    for episode_id in ["episode_001", "episode_002"]:
        episode_dir = Path(run_result.run_dir) / "episodes" / episode_id
        assert episode_dir.exists()
        assert (episode_dir / "summary.json").exists()
        assert (episode_dir / "episode_steps.csv").exists()
        assert (episode_dir / "episode_summary.csv").exists()
        assert len(list(episode_dir.glob("*.csv"))) >= 1

