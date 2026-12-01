from __future__ import annotations

"""Unit tests for run scheduler-context helpers.

These tests cover local defaults and Slurm-derived scheduler metadata used by
the run orchestrator when selecting partitions.
"""

from swmm_pilot.orchestration import from_env, from_slurm_env, local_default


def test_local_default_returns_single_partition_context() -> None:
    # Local defaults should produce a single-partition local scheduler context.
    context = local_default(hostname="local-host")

    assert context.scheduler_name == "local"
    assert context.partition_index == 0
    assert context.num_partitions == 1
    assert context.hostname == "local-host"


def test_from_slurm_env_maps_scheduler_fields() -> None:
    # Slurm env parsing should map job metadata onto scheduler-context fields.
    context = from_slurm_env(
        num_partitions=8,
        env={
            "SLURM_JOB_ID": "12345",
            "SLURM_ARRAY_TASK_ID": "3",
            "SLURMD_NODENAME": "node-a",
        },
    )

    assert context.scheduler_name == "slurm"
    assert context.scheduler_job_id == "12345"
    assert context.scheduler_task_id == "3"
    assert context.partition_index == 3
    assert context.num_partitions == 8
    assert context.hostname == "node-a"


def test_from_env_prefers_slurm_when_present() -> None:
    # Generic env parsing should prefer Slurm semantics when Slurm vars are present.
    context = from_env(
        num_partitions=4,
        env={
            "SLURM_JOB_ID": "777",
            "SLURM_ARRAY_TASK_ID": "1",
            "HOSTNAME": "cluster-node",
        },
    )

    assert context.scheduler_name == "slurm"
    assert context.scheduler_job_id == "777"
    assert context.scheduler_task_id == "1"
    assert context.partition_index == 1
    assert context.num_partitions == 4


def test_from_env_builds_local_partition_context_when_explicit() -> None:
    # Explicit local partition settings should bypass Slurm detection.
    context = from_env(
        partition_index=2,
        num_partitions=5,
        env={"HOSTNAME": "local-box"},
    )

    assert context.scheduler_name == "local"
    assert context.partition_index == 2
    assert context.num_partitions == 5
    assert context.hostname == "local-box"

