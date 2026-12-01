from __future__ import annotations

"""Unit tests for event materialization and execution-unit construction.

These tests verify that run events materialize into isolated runnable inputs
and that the resolved input path is injected into the env-facing execution unit.
"""

import json
from pathlib import Path

import pytest

from swmm_pilot.orchestration import (
    EventSpec,
    RunSpec,
    SchedulerContext,
    build_execution_unit,
    materialize_event,
)


def test_materialize_event_creates_isolated_work_dir_and_manifest(swmm_test_inp: Path, runtime_tmp_dir: Path) -> None:
    # Materializing an event should copy the base input once and update the event catalog.
    spec = RunSpec(experiment_id="exp_resolution", events=[])
    event = EventSpec(
        event_id="storm_a",
        base_input_file=swmm_test_inp,
        overrides={"options": {"START_DATE": "01/01/2001", "END_DATE": "01/02/2001"}},
        metadata={"rain_name": "storm_a"},
        tags={"split": "train"},
    )

    resolved = materialize_event(event, spec, runtime_tmp_dir / "run_001")

    assert resolved.work_dir == runtime_tmp_dir / "run_001"
    assert resolved.resolved_input_file.exists()
    resolved_text = resolved.resolved_input_file.read_text(encoding="utf-8")
    assert "START_DATE          01/01/2001" not in resolved_text
    assert resolved.resolved_input_file == runtime_tmp_dir / "run_001" / "inputs" / swmm_test_inp.name

    event_catalog = json.loads((resolved.work_dir / "events.json").read_text(encoding="utf-8"))
    assert event_catalog["events"][0]["event_id"] == "storm_a"
    assert event_catalog["events"][0]["input_overrides"]["options"]["START_DATE"] == "01/01/2001"
    assert event_catalog["events"][0]["tags"]["split"] == "train"
    assert event_catalog["events"][0]["metadata"]["rain_name"] == "storm_a"


def test_materialize_event_rejects_unsupported_override_sections(swmm_test_inp: Path, runtime_tmp_dir: Path) -> None:
    # Event overrides are intentionally limited to SWMM [OPTIONS] entries.
    spec = RunSpec(experiment_id="exp_resolution", events=[])
    event = EventSpec(
        event_id="storm_unsupported",
        base_input_file=swmm_test_inp,
        overrides={"curves": {"C1": "unsupported"}},
    )

    with pytest.raises(ValueError, match="Only overrides\\['options'\\] is supported"):
        materialize_event(event, spec, runtime_tmp_dir / "run_unsupported")


def test_build_execution_unit_injects_resolved_input_into_env_config(swmm_test_inp: Path, runtime_tmp_dir: Path) -> None:
    # Execution units should replace placeholder input paths with the resolved event input.
    run_spec = RunSpec(
        experiment_id="exp_unit",
        events=[],
        env_config={"max_steps": 2, "inp_path": "placeholder.inp"},
        backend="direct_executor",
        backend_config={"mode": "single"},
    )
    event = EventSpec(event_id="storm_b", base_input_file=swmm_test_inp)
    resolved = materialize_event(event, run_spec, runtime_tmp_dir / "run_002")

    unit = build_execution_unit(
        resolved,
        run_spec,
        SchedulerContext(partition_index=0, num_partitions=1),
        run_id="run_002",
    )

    assert unit.resolved_input_file == resolved.resolved_input_file
    assert unit.env_config["inp_path"] == str(resolved.resolved_input_file)
    assert unit.env_config["event_map"]["storm_b"]["inp_path"] == str(resolved.resolved_input_file)
    assert unit.env_config["event_order"] == ["storm_b"]
    assert unit.backend == "direct_executor"
    assert unit.backend_config["mode"] == "single"

