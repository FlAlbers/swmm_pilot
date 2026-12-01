"""Core dataclasses for run-level orchestration."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence


_DIRECT_EXECUTOR_BACKEND = "direct_executor"


@dataclass(frozen=True)
class EventSpec:
    """Declarative definition of one event case.

    ``overrides`` currently supports only ``{"options": {...}}`` for simple
    SWMM ``[OPTIONS]`` entries. Broader INP edits should use pre-rendered input
    files or a SWMM-aware parser before constructing the event spec.
    """

    event_id: str
    base_input_file: Path
    overrides: Mapping[str, Any] = field(default_factory=dict)
    tags: Mapping[str, str] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ResolvedEvent:
    """Resolved event pointing at the run-local input bundle and catalog root."""

    event_id: str
    source_input_file: Path
    resolved_input_file: Path
    work_dir: Path
    tags: Mapping[str, str] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RunSpec:
    """One logical run definition grouped under an experiment id."""

    experiment_id: str
    events: Sequence[EventSpec]
    env_config: Mapping[str, Any] = field(default_factory=dict)
    backend: str = _DIRECT_EXECUTOR_BACKEND
    backend_config: Mapping[str, Any] = field(default_factory=dict)
    tracking_config: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def resolved_backend(self) -> str:
        """Return the normalized backend name for this run."""
        return str(self.backend or _DIRECT_EXECUTOR_BACKEND).lower()

    @property
    def resolved_backend_config(self) -> Mapping[str, Any]:
        """Return the effective backend configuration for this run."""
        return self.backend_config


@dataclass(frozen=True)
class SchedulerContext:
    """Scheduler and partition metadata for one process."""

    scheduler_name: str | None = None
    scheduler_job_id: str | None = None
    scheduler_task_id: str | None = None
    partition_index: int = 0
    num_partitions: int = 1
    hostname: str | None = None

    @classmethod
    def local_default(cls, *, hostname: str | None = None) -> "SchedulerContext":
        from .scheduler_context import local_default

        return local_default(hostname=hostname)

    @classmethod
    def from_slurm_env(
        cls,
        *,
        partition_index: int | None = None,
        num_partitions: int | None = None,
        env: Mapping[str, str] | None = None,
    ) -> "SchedulerContext":
        from .scheduler_context import from_slurm_env

        return from_slurm_env(
            partition_index=partition_index,
            num_partitions=num_partitions,
            env=env,
        )

    @classmethod
    def from_env(
        cls,
        *,
        partition_index: int | None = None,
        num_partitions: int | None = None,
        env: Mapping[str, str] | None = None,
    ) -> "SchedulerContext":
        from .scheduler_context import from_env

        return from_env(
            partition_index=partition_index,
            num_partitions=num_partitions,
            env=env,
        )


@dataclass(frozen=True)
class ExecutionUnit:
    """Bridge object handed from run orchestration to execution adapters."""

    experiment_id: str
    run_id: str
    event_id: str
    resolved_input_file: Path
    work_dir: Path
    env_config: Mapping[str, Any]
    backend: str
    backend_config: Mapping[str, Any]
    scheduler_context: SchedulerContext
    event_tags: Mapping[str, str] = field(default_factory=dict)
    event_metadata: Mapping[str, Any] = field(default_factory=dict)
