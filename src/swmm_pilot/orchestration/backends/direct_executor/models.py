"""Models used by the direct executor backend."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, TYPE_CHECKING

if TYPE_CHECKING:
    from swmm_pilot.env.swmm_gym import SwmmGym


ActionFn = Callable[["SwmmGym", Any, dict[str, Any], int], Any]


@dataclass(frozen=True)
class DirectExecutorConfig:
    """Configuration for direct execution."""

    output_root: str = str(Path("runs"))
    mode: str = "single"
    policy: str | ActionFn = "sample"
    num_workers: int = 1
    write_episode_logs: bool = True
    write_env_artifacts: bool = True
    mlflow_tracking_uri: str | None = None
    mlflow_experiment: str | None = None
    mlflow_run_name: str | None = None
    show_progress: bool = False


@dataclass(frozen=True)
class DirectExecutorIdentity:
    """Stable identifiers for one orchestrated run and its scheduler context."""

    run_id: str
    job_id: str | None = None
    task_id: str | None = None
    shard_index: int | None = None
    num_shards: int | None = None


@dataclass(frozen=True)
class DirectExecutorJob:
    """One runnable direct executor job."""

    episode_id: str
    env_config: dict[str, Any]
    seed: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DirectExecutorJobResult:
    """Structured result for one executor job."""

    episode_id: str
    status: str
    reward: float | None
    steps: int
    terminated: bool
    truncated: bool
    run_id: str
    job_id: str | None
    task_id: str | None
    shard_index: int | None
    num_shards: int | None
    worker_index: int
    env_index: int
    event_id: str | None
    seed: int | None
    output_dir: str
    env_artifact_dir: str | None = None
    step_log_path: str | None = None
    summary_log_path: str | None = None
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DirectExecutorRunResult:
    """Top-level result for one direct executor backend invocation."""

    run_dir: str
    manifest_path: str
    config_path: str
    aggregate_csv_path: str
    aggregate_metrics_path: str
    results: list[DirectExecutorJobResult]


__all__ = [
    "ActionFn",
    "DirectExecutorConfig",
    "DirectExecutorIdentity",
    "DirectExecutorJob",
    "DirectExecutorRunResult",
    "DirectExecutorJobResult",
]
