from __future__ import annotations

"""Unit tests for RLlib distributed runtime and Ray launch planning helpers.

These tests cover how Slurm-style environment variables are translated into
distributed runtime roles and how those resolved roles map onto `ray start`
and `ray.init(...)` connection settings.
"""

import pytest

from swmm_pilot.training import (
    build_ray_init_kwargs,
    build_ray_start_command,
    resolve_distributed_runtime,
    resolve_ray_init_plan,
)


def test_resolve_distributed_runtime_defaults_to_standalone() -> None:
    # A non-Slurm environment should resolve to a standalone local runtime.
    runtime = resolve_distributed_runtime(env={"HOSTNAME": "local-box"})

    assert runtime.role == "standalone"
    assert runtime.num_nodes == 1
    assert runtime.node_rank == 0
    assert runtime.hostname == "local-box"
    assert runtime.head_host == "local-box"
    assert runtime.ray_address is None


def test_resolve_distributed_runtime_marks_head_node_from_slurm_env() -> None:
    # Node 0 of a multi-node Slurm job should become the Ray head node.
    runtime = resolve_distributed_runtime(
        env={
            "SLURM_JOB_NUM_NODES": "3",
            "SLURM_NODEID": "0",
            "SLURMD_NODENAME": "node-a",
            "SLURM_JOB_ID": "123",
            "SLURM_ARRAY_TASK_ID": "7",
        }
    )

    assert runtime.role == "head"
    assert runtime.num_nodes == 3
    assert runtime.node_rank == 0
    assert runtime.head_host == "node-a"
    assert runtime.ray_address == "node-a:6379"
    assert runtime.scheduler_job_id == "123"
    assert runtime.scheduler_task_id == "7"


def test_resolve_distributed_runtime_marks_worker_node_when_head_host_provided() -> None:
    # Non-zero Slurm nodes should resolve as workers when the head host is known.
    runtime = resolve_distributed_runtime(
        head_host="head-node",
        env={
            "SLURM_JOB_NUM_NODES": "3",
            "SLURM_NODEID": "2",
            "SLURMD_NODENAME": "node-c",
        },
    )

    assert runtime.role == "worker"
    assert runtime.node_rank == 2
    assert runtime.head_host == "head-node"
    assert runtime.ray_address == "head-node:6379"


def test_build_ray_start_command_for_head_node() -> None:
    # Head-node launch commands should include head-only Ray startup flags.
    runtime = resolve_distributed_runtime(
        env={
            "SLURM_JOB_NUM_NODES": "2",
            "SLURM_NODEID": "0",
            "SLURMD_NODENAME": "head-node",
        }
    )

    command = build_ray_start_command(runtime, num_cpus=8, num_gpus=1.0)

    assert command[0:3] == ["ray", "start", "--head"]
    assert "--node-ip-address=head-node" in command
    assert "--port=6379" in command
    assert "--num-cpus=8" in command
    assert "--num-gpus=1.0" in command
    assert "--block" in command


def test_build_ray_start_command_for_worker_node_requires_head_host() -> None:
    # Worker launch planning should fail when no Ray head address can be derived.
    runtime = resolve_distributed_runtime(
        env={
            "SLURM_JOB_NUM_NODES": "2",
            "SLURM_NODEID": "1",
            "SLURMD_NODENAME": "worker-node",
        }
    )

    with pytest.raises(ValueError):
        build_ray_start_command(runtime)


def test_build_ray_init_kwargs_for_distributed_runtime() -> None:
    # Distributed drivers should connect to the resolved Ray head address.
    runtime = resolve_distributed_runtime(
        head_host="head-node",
        env={
            "SLURM_JOB_NUM_NODES": "2",
            "SLURM_NODEID": "1",
            "SLURMD_NODENAME": "worker-node",
        },
    )

    init_kwargs = build_ray_init_kwargs(runtime)

    assert init_kwargs == {"address": "head-node:6379"}


def test_resolve_ray_init_plan_skips_standalone_runtime() -> None:
    plan = resolve_ray_init_plan(env={"HOSTNAME": "local-box"})

    assert plan.should_init is False
    assert dict(plan.init_kwargs) == {}
    assert plan.source == "standalone"
    assert plan.runtime.role == "standalone"


def test_resolve_ray_init_plan_uses_distributed_runtime_address() -> None:
    plan = resolve_ray_init_plan(
        env={
            "SLURM_JOB_NUM_NODES": "2",
            "SLURM_NODEID": "0",
            "SLURMD_NODENAME": "head-node",
        }
    )

    assert plan.should_init is True
    assert dict(plan.init_kwargs) == {"address": "head-node:6379"}
    assert plan.source == "distributed_runtime"
    assert plan.runtime.role == "head"


def test_resolve_ray_init_plan_prefers_explicit_address_env() -> None:
    plan = resolve_ray_init_plan(
        env={
            "HOSTNAME": "local-box",
            "SWMM_PILOT_RAY_ADDRESS": "ray-cluster.example:6380",
        }
    )

    assert plan.should_init is True
    assert dict(plan.init_kwargs) == {"address": "ray-cluster.example:6380"}
    assert plan.source == "explicit_address"


def test_resolve_ray_init_plan_can_be_disabled() -> None:
    plan = resolve_ray_init_plan(
        env={
            "SLURM_JOB_NUM_NODES": "2",
            "SLURM_NODEID": "0",
            "SLURMD_NODENAME": "head-node",
            "SWMM_PILOT_AUTO_RAY_INIT": "0",
        }
    )

    assert plan.should_init is False
    assert dict(plan.init_kwargs) == {}
    assert plan.source == "disabled"
