from __future__ import annotations

"""Unit tests for run-level status propagation from execution adapters."""

from pathlib import Path
from typing import Mapping

from swmm_pilot.orchestration.backends.adapter_base import ExecutionResult
from swmm_pilot.orchestration.backends.direct_executor import (
    DirectExecutorRunResult,
    DirectExecutorJobResult,
)
from swmm_pilot.orchestration.backends.direct_executor.outputs import (
    _direct_executor_run_status,
)
from swmm_pilot.orchestration.orchestration_models import RunSpec, SchedulerContext
from swmm_pilot.orchestration.orchestrator import RunOrchestrator


class _RecordingTracker:
    """Minimal run tracker that records the final status."""

    def __init__(self) -> None:
        self.ended_status: str | None = None

    def start_run(
        self,
        *,
        experiment_id: str,
        run_id: str,
        tags: Mapping[str, str] | None = None,
    ) -> None:
        del experiment_id, run_id, tags

    def log_params(self, params: Mapping[str, object]) -> None:
        del params

    def log_tags(self, tags: Mapping[str, str]) -> None:
        del tags

    def log_metrics(self, metrics: Mapping[str, float], step: int | None = None) -> None:
        del metrics, step

    def log_artifact(self, path: str) -> None:
        del path

    def end_run(self, status: str = "FINISHED") -> None:
        self.ended_status = status


class _FailedAdapter:
    """Execution adapter stub that returns a failed normalized result."""

    backend_name = "failed_backend"

    def execute(self, **kwargs) -> ExecutionResult:
        del kwargs
        return ExecutionResult(
            backend_name=self.backend_name,
            output_dir="unused",
            status="FAILED",
            metrics={"episodes_failed": 1},
        )


def test_run_orchestrator_uses_execution_result_status(tmp_path: Path) -> None:
    # Adapter-level failures should be reflected in run tracking status.
    tracker = _RecordingTracker()
    orchestrator = RunOrchestrator(
        run_tracker=tracker,
        execution_adapters={"failed_backend": _FailedAdapter()},
    )
    spec = RunSpec(
        experiment_id="exp_failed_status",
        events=[],
        backend="failed_backend",
        backend_config={"output_root": str(tmp_path)},
    )

    result = orchestrator.run(
        spec,
        SchedulerContext.local_default(hostname="test-host"),
        run_id="run_failed_status",
    )

    assert result.execution_result.status == "FAILED"
    assert tracker.ended_status == "FAILED"


def test_direct_executor_run_status_fails_when_any_job_failed(tmp_path: Path) -> None:
    # Direct executor execution can complete the adapter call while one executor job failed.
    run_result = DirectExecutorRunResult(
        run_dir=str(tmp_path),
        manifest_path=str(tmp_path / "manifest.json"),
        config_path=str(tmp_path / "config.json"),
        aggregate_csv_path=str(tmp_path / "aggregate.csv"),
        aggregate_metrics_path=str(tmp_path / "metrics.json"),
        results=[
            DirectExecutorJobResult(
                episode_id="ok",
                status="completed",
                reward=1.0,
                steps=1,
                terminated=True,
                truncated=False,
                run_id="run",
                job_id=None,
                task_id=None,
                shard_index=None,
                num_shards=None,
                worker_index=0,
                env_index=0,
                event_id="ok",
                seed=None,
                output_dir=str(tmp_path / "ok"),
            ),
            DirectExecutorJobResult(
                episode_id="bad",
                status="failed",
                reward=None,
                steps=0,
                terminated=False,
                truncated=False,
                run_id="run",
                job_id=None,
                task_id=None,
                shard_index=None,
                num_shards=None,
                worker_index=0,
                env_index=0,
                event_id="bad",
                seed=None,
                output_dir=str(tmp_path / "bad"),
                error="boom",
            ),
        ],
    )

    assert _direct_executor_run_status(run_result) == "FAILED"
