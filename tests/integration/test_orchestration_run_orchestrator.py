from __future__ import annotations

"""Integration tests for run orchestration through backend adapters.

These tests cover partition selection, event materialization, and handoff into
the backend layer through the `RunOrchestrator`.
"""

import csv
from pathlib import Path

import pytest

from swmm_pilot.env.swmm_gym import ControlSpec
from swmm_pilot.orchestration import EventSpec, RunOrchestrator, RunSpec, SchedulerContext
from swmm_pilot.tracking import NullRunTracker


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


@pytest.mark.integration
def test_run_orchestrator_runs_selected_partition(swmm_test_inp: Path, runtime_tmp_dir: Path) -> None:
    # The orchestrator should resolve and run only the events owned by the selected partition.
    spec = RunSpec(
        experiment_id="astlingen_partitioned_eval",
        events=[
            EventSpec(event_id="event_a", base_input_file=swmm_test_inp, metadata={"seed": 1}),
            EventSpec(event_id="event_b", base_input_file=swmm_test_inp, metadata={"seed": 2}),
        ],
        env_config=_base_env_config(),
        backend="direct_executor",
        backend_config={
            "output_root": str(runtime_tmp_dir),
            "mode": "single",
            "policy": "zero",
            "write_episode_logs": True,
            "write_env_artifacts": True,
        },
        metadata={"purpose": "integration-test"},
    )
    orchestrator = RunOrchestrator(run_tracker=NullRunTracker())

    result = orchestrator.run(
        spec,
        SchedulerContext(
            scheduler_name="local",
            partition_index=1,
            num_partitions=2,
            hostname="test-host",
        ),
        run_id="experiment_exec_test",
    )

    assert result.experiment_id == "astlingen_partitioned_eval"
    assert result.run_id == "experiment_exec_test"
    assert result.backend == "direct_executor"
    assert result.selected_event_ids == ["event_b"]
    assert len(result.resolved_events) == 1
    assert len(result.execution_units) == 1
    assert Path(result.run_manifest_path).exists()

    execution_result = result.execution_result
    assert execution_result.backend_name == "direct_executor"
    run_result = execution_result.raw_result
    assert Path(run_result.run_dir).exists()
    assert len(run_result.results) == 1
    assert run_result.results[0].status == "completed"
    assert run_result.results[0].episode_id == "event_b"

    with Path(run_result.aggregate_csv_path).open(newline="", encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    assert len(rows) == 1
    assert rows[0]["episode_id"] == "event_b"

