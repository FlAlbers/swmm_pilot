"""Manual smoke test for run-level MLflow tracking.

This script is intentionally Python-first:
- no CLI surface
- fixed local config at the top
- runs one short orchestrated run through RunOrchestrator
- verifies the MLflow run after tracking completes
"""

from __future__ import annotations

from pathlib import Path
import os

from scripts.smoke_tests._shared import print_result, resolve_smoke_astlingen_input
from swmm_pilot.env.swmm_gym import ControlSpec
from swmm_pilot.orchestration import EventSpec, RunOrchestrator, RunSpec, SchedulerContext
from swmm_pilot.tracking import MlflowRunTracker
from swmm_pilot.training import default_mlflow_tracking_uri


SHARED_ROOT_ENV_VAR = "SWMM_PILOT_SHARED_ROOT"
SHARED_ROOT = Path(os.environ.get(SHARED_ROOT_ENV_VAR, ".")).resolve()
MLFLOW_TRACKING_URI = default_mlflow_tracking_uri(SHARED_ROOT)
MLFLOW_EXPERIMENT_NAME = "swmm_pilot_smoke"

OUTPUT_ROOT = Path("runs/ray_results").resolve()
RUN_ID = "swmm_mlflow_tracker_smoke"
EXPERIMENT_ID = "swmm_mlflow_tracker_smoke"

BASE_INPUT_FILE = resolve_smoke_astlingen_input(shared_root=SHARED_ROOT)

OBSERVATION_SPEC = [
    "node.J1.depth",
    "node.J1.flood_vol_delta",
    "link.C1.flow",
    "system.rainfall",
    "system.flood_vol_delta",
    "system.time_sin",
    "system.time_cos",
]

CONTROL_SPECS = [
    ControlSpec(
        asset_type="orifice",
        target_name="V1",
        control_field="setting",
        action_mode="continuous",
        bounds=(0.0, 1.0),
    )
]


def _build_run_spec() -> RunSpec:
    return RunSpec(
        experiment_id=EXPERIMENT_ID,
        events=[
            EventSpec(
                event_id="astlingen_event_001",
                base_input_file=BASE_INPUT_FILE,
                metadata={"seed": 1, "rain_case": "dec15"},
                tags={"split": "smoke"},
            )
        ],
        env_config={
            "observation_spec": OBSERVATION_SPEC,
            "control_specs": CONTROL_SPECS,
            "control_interval_sec": 300,
            "max_steps": 2,
        },
        backend="direct_executor",
        backend_config={
            "output_root": str(OUTPUT_ROOT),
            "mode": "single",
            "policy": "zero",
            "write_episode_logs": True,
            "write_env_artifacts": True,
        },
        tracking_config={
            "tracking_uri": MLFLOW_TRACKING_URI,
            "experiment_name": MLFLOW_EXPERIMENT_NAME,
        },
        metadata={
            "purpose": "smoke",
            "tracking_backend": "mlflow",
        },
    )


def _verify_mlflow_run(tracker: MlflowRunTracker) -> dict[str, object]:
    if tracker.mlflow_run_id is None:
        raise RuntimeError("MlflowRunTracker did not capture a backend mlflow_run_id.")

    try:
        import mlflow
        from mlflow.tracking import MlflowClient
    except Exception as exc:
        raise RuntimeError("MLflow must be installed to run this smoke test.") from exc

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    run = mlflow.get_run(tracker.mlflow_run_id)
    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
    artifacts = client.list_artifacts(tracker.mlflow_run_id)

    tags = run.data.tags
    metrics = run.data.metrics

    assert tags["experiment_id"] == EXPERIMENT_ID
    assert tags["run_id"] == RUN_ID
    assert tags["scheduler_name"] == "local"
    assert tags["partition_index"] == "0"
    assert "event_count_selected" in run.data.params
    assert "episodes_total" in metrics

    return {
        "mlflow_run_id": tracker.mlflow_run_id,
        "artifact_count": len(artifacts),
        "metric_keys": sorted(metrics.keys()),
        "status": run.info.status,
    }


def main() -> None:
    MLFLOW_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    tracker = MlflowRunTracker(
        tracking_uri=MLFLOW_TRACKING_URI,
        experiment_name=MLFLOW_EXPERIMENT_NAME,
        run_name=RUN_ID,
    )
    orchestrator = RunOrchestrator(run_tracker=tracker)

    result = orchestrator.run(
        _build_run_spec(),
        SchedulerContext.local_default(),
        run_id=RUN_ID,
    )
    verification = _verify_mlflow_run(tracker)
    print_result(
        "smoke_test_mlflow_tracker",
        run_id=result.run_id,
        mlflow_run_id=verification["mlflow_run_id"],
        artifact_count=verification["artifact_count"],
        status=verification["status"],
        output_dir=result.execution_result.output_dir,
    )


if __name__ == "__main__":
    main()
