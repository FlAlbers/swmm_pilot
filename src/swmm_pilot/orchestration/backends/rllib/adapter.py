"""RLlib execution adapter over the backend-specific training code."""

from __future__ import annotations

from typing import Any, Sequence

from swmm_pilot.training import TrainingRunResult
from swmm_pilot.training.rllib_algo_ppo import (
    PpoTrainingSpec,
    build_rllib_ppo_algo,
    prepare_env_config_for_worker,
    validate_rllib_ppo_spec,
)
from swmm_pilot.training.rllib_runtime import (
    _infer_partition_count,
    build_training_run_result,
    build_tuner,
    run_rllib_ppo_training,
)

from ..adapter_base import ExecutionResult
from .spec_builder import build_rllib_training_spec_from_run


def prepare_rllib_env_config_for_worker(cfg: Any) -> dict[str, Any]:
    """Public facade for RLlib worker-local env-config shaping."""
    return prepare_env_config_for_worker(cfg)


def validate_rllib_execution_spec(spec: PpoTrainingSpec) -> None:
    """Public facade for RLlib topology validation."""
    validate_rllib_ppo_spec(spec, infer_partition_count=_infer_partition_count)


class RllibExecutionAdapter:
    """Execution adapter for RLlib-backed distributed training and evaluation."""

    backend_name = "rllib"

    def build_algo(self, spec: PpoTrainingSpec, trial_dir: str):
        """Build one RLlib PPO algorithm for the given execution spec."""
        return build_rllib_ppo_algo(spec, trial_dir)

    def build_tuner(self, spec: PpoTrainingSpec):
        """Build one Ray Tune tuner for the given execution spec."""
        return build_tuner(spec)

    def build_result(self, spec: PpoTrainingSpec) -> TrainingRunResult:
        """Build a high-level execution summary for the given RLlib spec."""
        return build_training_run_result(spec)

    def run_training_spec(self, spec: PpoTrainingSpec) -> tuple[Any, TrainingRunResult]:
        """Delegate actual RLlib execution to the training runtime."""
        return run_rllib_ppo_training(spec)

    def build_training_spec(
        self,
        *,
        spec: Any,
        run_id: str,
        scheduler_context: Any,
        execution_units: Sequence[Any],
    ) -> PpoTrainingSpec:
        """Translate a run-orchestration request into an RLlib training spec."""
        return build_rllib_training_spec_from_run(
            spec=spec,
            run_id=run_id,
            scheduler_context=scheduler_context,
            execution_units=execution_units,
        )

    def execute(
        self,
        *,
        spec: Any,
        run_id: str,
        scheduler_context: Any,
        execution_units: Sequence[Any],
    ) -> ExecutionResult:
        """Run one orchestrated RLlib Tune job and return a normalized result."""
        training_spec = self.build_training_spec(
            spec=spec,
            run_id=run_id,
            scheduler_context=scheduler_context,
            execution_units=execution_units,
        )
        result_grid, run_result = self.run_training_spec(training_spec)
        return ExecutionResult(
            backend_name=self.backend_name,
            output_dir=run_result.output_dir,
            raw_result=result_grid,
            metadata=_build_execution_metadata(run_result),
        )

    def execute_training_spec(self, spec: PpoTrainingSpec) -> ExecutionResult:
        """Run a pre-built RLlib training spec.

        This preserves the old RLlib-specific call path while keeping
        ``execute(...)`` compatible with the orchestration backend protocol.
        """
        result_grid, run_result = self.run_training_spec(spec)
        return ExecutionResult(
            backend_name=self.backend_name,
            output_dir=run_result.output_dir,
            raw_result=result_grid,
            metadata=_build_execution_metadata(run_result),
        )


def _build_execution_metadata(run_result: TrainingRunResult) -> dict[str, Any]:
    """Return normalized metadata for one RLlib execution result."""
    return {
        "experiment_id": run_result.experiment_id,
        "run_id": run_result.run_id,
        "total_rollout_workers": run_result.total_rollout_workers,
        "partition_count": run_result.partition_count,
        **dict(run_result.metadata),
    }


__all__ = [
    "PpoTrainingSpec",
    "prepare_rllib_env_config_for_worker",
    "validate_rllib_execution_spec",
    "build_rllib_training_spec_from_run",
    "RllibExecutionAdapter",
]
