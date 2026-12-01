"""Top-level run orchestration above concrete backend adapters."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

from swmm_pilot._json import _write_json
from swmm_pilot.tracking import NullRunTracker, RunTracker

from .backends.adapter_base import ExecutionAdapter, ExecutionResult
from .backends.direct_executor import DirectExecutorAdapter
from .event_materialization import build_execution_unit, materialize_event
from .event_partitioning import select_partition
from .orchestration_models import ExecutionUnit, ResolvedEvent, RunSpec, SchedulerContext


@dataclass(frozen=True)
class RunResult:
    """Top-level result for one orchestrated run."""

    experiment_id: str
    run_id: str
    backend: str
    selected_event_ids: list[str]
    resolved_events: list[ResolvedEvent]
    execution_units: list[ExecutionUnit]
    execution_result: ExecutionResult
    run_manifest_path: str

    @property
    def backend_result(self) -> Any:
        """Return the backend-specific raw execution result."""
        return self.execution_result.raw_result


def _default_run_id(experiment_id: str) -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    return f"{experiment_id}_{stamp}"


class _LazyRllibExecutionAdapter:
    """Lazy RLlib adapter proxy so core orchestration does not import Ray eagerly."""

    backend_name = "rllib"

    def execute(
        self,
        *,
        spec: Any,
        run_id: str,
        scheduler_context: Any,
        execution_units: Sequence[Any],
    ) -> ExecutionResult:
        from .backends.rllib import RllibExecutionAdapter

        return RllibExecutionAdapter().execute(
            spec=spec,
            run_id=run_id,
            scheduler_context=scheduler_context,
            execution_units=execution_units,
        )


def _default_backend_adapters() -> dict[str, ExecutionAdapter]:
    """Return the default execution-adapter registry."""
    return {
        "direct_executor": DirectExecutorAdapter(),
        "rllib": _LazyRllibExecutionAdapter(),
    }


class RunOrchestrator:
    """Resolve, partition, execute, and track one run."""

    def __init__(
        self,
        run_tracker: RunTracker | None = None,
        execution_adapters: Mapping[str, ExecutionAdapter] | None = None,
    ):
        self._run_tracker = run_tracker or NullRunTracker()
        self._execution_adapters = dict(
            _default_backend_adapters() if execution_adapters is None else execution_adapters
        )

    def run(
        self,
        spec: RunSpec,
        scheduler_context: SchedulerContext,
        *,
        run_id: str | None = None,
    ) -> RunResult:
        resolved_run_id = run_id or _default_run_id(spec.experiment_id)
        backend_name = spec.resolved_backend
        backend_config = dict(spec.resolved_backend_config)
        output_root = str(backend_config.get("output_root", Path("runs")))
        run_root = Path(output_root) / resolved_run_id
        selected_events = select_partition(
            spec.events,
            scheduler_context.partition_index,
            scheduler_context.num_partitions,
        )
        try:
            execution_adapter = self._execution_adapters[backend_name]
        except KeyError as exc:
            raise ValueError(f"Unsupported run backend: {backend_name}") from exc

        self._run_tracker.start_run(
            experiment_id=spec.experiment_id,
            run_id=resolved_run_id,
            tags={
                "scheduler_name": scheduler_context.scheduler_name or "local",
                "scheduler_job_id": scheduler_context.scheduler_job_id or "",
                "scheduler_task_id": scheduler_context.scheduler_task_id or "",
                "partition_index": str(scheduler_context.partition_index),
                "num_partitions": str(scheduler_context.num_partitions),
            },
        )
        try:
            self._run_tracker.log_params(
                {
                    "event_count_total": len(spec.events),
                    "event_count_selected": len(selected_events),
                    "execution_backend": backend_name,
                    "execution_mode": backend_config.get("mode", "single"),
                    "execution_num_workers": backend_config.get("num_workers", 1),
                }
            )
            self._run_tracker.log_tags({str(key): str(value) for key, value in spec.metadata.items()})

            resolved_events = [materialize_event(event, spec, run_root) for event in selected_events]
            execution_units = [
                build_execution_unit(event, spec, scheduler_context, resolved_run_id)
                for event in resolved_events
            ]

            run_manifest_path = run_root / "run_manifest.json"
            _write_json(
                run_manifest_path,
                {
                    "experiment_id": spec.experiment_id,
                    "run_id": resolved_run_id,
                    "backend": backend_name,
                    "backend_config": backend_config,
                    "scheduler_context": asdict(scheduler_context),
                    "selected_event_ids": [event.event_id for event in selected_events],
                    "tracking_config": dict(spec.tracking_config),
                    "metadata": dict(spec.metadata),
                },
            )

            execution_result = execution_adapter.execute(
                spec=spec,
                run_id=resolved_run_id,
                scheduler_context=scheduler_context,
                execution_units=execution_units,
            )

            self._run_tracker.log_artifact(str(run_manifest_path))
            for artifact_path in execution_result.artifact_paths:
                self._run_tracker.log_artifact(artifact_path)
            metrics = {
                key: float(value)
                for key, value in execution_result.metrics.items()
                if value is not None
            }
            if metrics:
                self._run_tracker.log_metrics(metrics)
            self._run_tracker.end_run(status=execution_result.status)

            return RunResult(
                experiment_id=spec.experiment_id,
                run_id=resolved_run_id,
                backend=backend_name,
                selected_event_ids=[event.event_id for event in selected_events],
                resolved_events=resolved_events,
                execution_units=execution_units,
                execution_result=execution_result,
                run_manifest_path=str(run_manifest_path),
            )
        except Exception:
            self._run_tracker.end_run(status="FAILED")
            raise
