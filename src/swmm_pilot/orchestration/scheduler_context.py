"""Helpers for building scheduler context from local or Slurm metadata."""

from __future__ import annotations

import os
from typing import Mapping

from .orchestration_models import SchedulerContext


def local_default(*, hostname: str | None = None) -> SchedulerContext:
    """Return a single-partition local scheduler context."""
    return SchedulerContext(
        scheduler_name="local",
        partition_index=0,
        num_partitions=1,
        hostname=hostname or os.environ.get("COMPUTERNAME") or os.environ.get("HOSTNAME"),
    )


def from_slurm_env(
    *,
    partition_index: int | None = None,
    num_partitions: int | None = None,
    env: Mapping[str, str] | None = None,
) -> SchedulerContext:
    """Build a scheduler context from Slurm environment variables."""
    values = dict(os.environ if env is None else env)
    resolved_partition_index = int(
        partition_index if partition_index is not None else values.get("SLURM_ARRAY_TASK_ID", 0)
    )
    resolved_num_partitions = int(
        num_partitions
        if num_partitions is not None
        else values.get("SLURM_ARRAY_TASK_COUNT", 1)
    )
    return SchedulerContext(
        scheduler_name="slurm",
        scheduler_job_id=values.get("SLURM_JOB_ID"),
        scheduler_task_id=values.get("SLURM_ARRAY_TASK_ID"),
        partition_index=resolved_partition_index,
        num_partitions=resolved_num_partitions,
        hostname=values.get("SLURMD_NODENAME") or values.get("HOSTNAME"),
    )


def from_env(
    *,
    partition_index: int | None = None,
    num_partitions: int | None = None,
    env: Mapping[str, str] | None = None,
) -> SchedulerContext:
    """Build a scheduler context from generic environment metadata."""
    values = dict(os.environ if env is None else env)
    if partition_index is None and num_partitions is None and "SLURM_JOB_ID" in values:
        return from_slurm_env(env=values)
    if "SLURM_JOB_ID" in values:
        return from_slurm_env(
            partition_index=partition_index,
            num_partitions=num_partitions,
            env=values,
        )
    return SchedulerContext(
        scheduler_name="local",
        partition_index=int(partition_index or 0),
        num_partitions=int(num_partitions or 1),
        hostname=values.get("HOSTNAME") or values.get("COMPUTERNAME"),
    )
