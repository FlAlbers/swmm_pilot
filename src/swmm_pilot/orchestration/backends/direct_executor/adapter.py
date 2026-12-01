"""Direct executor adapter for single-process or multiprocessing runs."""

from __future__ import annotations

from typing import Any, Sequence

from ..adapter_base import ExecutionResult
from .models import (
    DirectExecutorConfig,
    DirectExecutorIdentity,
    DirectExecutorJob,
    DirectExecutorRunResult,
    DirectExecutorJobResult,
)
from .outputs import _direct_executor_run_status, _extract_numeric_metrics
from .spec import (
    _build_direct_executor_identity,
    _build_direct_executor_job,
    _resolve_direct_executor_config,
)


class DirectExecutorAdapter:
    """Backend adapter for direct single-process or multiprocessing runs."""

    backend_name = "direct_executor"

    def execute(
        self,
        *,
        spec: Any,
        run_id: str,
        scheduler_context: Any,
        execution_units: Sequence[Any],
    ) -> ExecutionResult:
        config = _resolve_direct_executor_config(getattr(spec, "resolved_backend_config"))
        identity = _build_direct_executor_identity(scheduler_context, run_id)
        jobs = [_build_direct_executor_job(unit) for unit in execution_units]
        mode = config.mode.lower()
        from .runtime import _run_multiprocess, _run_single

        if mode == "multiprocess":
            run_result = _run_multiprocess(jobs, config, identity)
        elif mode == "single":
            run_result = _run_single(jobs, config, identity)
        else:
            raise ValueError(f"Unsupported direct executor mode: {config.mode}")

        return ExecutionResult(
            backend_name=self.backend_name,
            output_dir=run_result.run_dir,
            status=_direct_executor_run_status(run_result),
            artifact_paths=(
                run_result.manifest_path,
                run_result.config_path,
                run_result.aggregate_csv_path,
                run_result.aggregate_metrics_path,
            ),
            metrics=_extract_numeric_metrics(run_result),
            raw_result=run_result,
            metadata={
                "mode": mode,
                "num_workers": config.num_workers,
                "job_count": len(run_result.results),
            },
        )


__all__ = [
    "DirectExecutorAdapter",
    "DirectExecutorConfig",
    "DirectExecutorIdentity",
    "DirectExecutorJob",
    "DirectExecutorRunResult",
    "DirectExecutorJobResult",
]
