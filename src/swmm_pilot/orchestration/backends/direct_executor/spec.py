"""Spec and identity builders for the direct executor backend."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from .models import DirectExecutorConfig, DirectExecutorIdentity, DirectExecutorJob


def _resolve_direct_executor_config(values: Mapping[str, Any]) -> DirectExecutorConfig:
    """Normalize one mapping into a typed direct executor config."""
    raw = dict(values)
    return DirectExecutorConfig(
        output_root=str(raw.get("output_root", Path("runs"))),
        mode=str(raw.get("mode", "single")),
        policy=raw.get("policy", "sample"),
        num_workers=int(raw.get("num_workers", 1)),
        write_episode_logs=bool(raw.get("write_episode_logs", True)),
        write_env_artifacts=bool(raw.get("write_env_artifacts", True)),
        mlflow_tracking_uri=raw.get("mlflow_tracking_uri"),
        mlflow_experiment=raw.get("mlflow_experiment"),
        mlflow_run_name=raw.get("mlflow_run_name"),
        show_progress=bool(raw.get("show_progress", False)),
    )


def _build_direct_executor_identity(scheduler_context: Any, run_id: str) -> DirectExecutorIdentity:
    """Build one backend identity from run and scheduler metadata."""
    return DirectExecutorIdentity(
        run_id=run_id,
        job_id=getattr(scheduler_context, "scheduler_job_id", None),
        task_id=getattr(scheduler_context, "scheduler_task_id", None),
        shard_index=getattr(scheduler_context, "partition_index", None),
        num_shards=getattr(scheduler_context, "num_partitions", None),
    )


def _build_direct_executor_job(unit: Any) -> DirectExecutorJob:
    """Translate one execution unit into one direct executor job."""
    seed_value = getattr(unit, "event_metadata", {}).get("seed")
    seed = int(seed_value) if isinstance(seed_value, int) else None
    scheduler_context = getattr(unit, "scheduler_context")
    return DirectExecutorJob(
        episode_id=getattr(unit, "event_id"),
        env_config=dict(getattr(unit, "env_config")),
        seed=seed,
        metadata={
            "experiment_id": getattr(unit, "experiment_id"),
            "run_id": getattr(unit, "run_id"),
            "event_id": getattr(unit, "event_id"),
            "scheduler_job_id": getattr(scheduler_context, "scheduler_job_id", None),
            "scheduler_task_id": getattr(scheduler_context, "scheduler_task_id", None),
            "partition_index": getattr(scheduler_context, "partition_index", 0),
            "num_partitions": getattr(scheduler_context, "num_partitions", 1),
            **dict(getattr(unit, "event_tags", {})),
            **dict(getattr(unit, "event_metadata", {})),
        },
    )


__all__ = [
    "_build_direct_executor_identity",
    "_build_direct_executor_job",
    "_resolve_direct_executor_config",
]
