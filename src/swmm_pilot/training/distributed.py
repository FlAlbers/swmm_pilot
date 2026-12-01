"""Distributed training runtime and launch planning helpers."""

from __future__ import annotations

import os
import socket
from dataclasses import dataclass
from typing import Any, Literal, Mapping


NodeRole = Literal["standalone", "head", "worker"]


@dataclass(frozen=True)
class DistributedRuntimeContext:
    """Resolved distributed runtime context for one training process."""

    role: NodeRole
    num_nodes: int
    node_rank: int
    hostname: str
    head_host: str | None = None
    head_port: int = 6379
    dashboard_port: int = 8265
    scheduler_job_id: str | None = None
    scheduler_task_id: str | None = None

    @property
    def is_distributed(self) -> bool:
        """Return whether this process participates in a multi-node run."""
        return self.role != "standalone"

    @property
    def ray_address(self) -> str | None:
        """Return the Ray address for this runtime, when distributed."""
        if not self.is_distributed or self.head_host is None:
            return None
        return f"{self.head_host}:{self.head_port}"


@dataclass(frozen=True)
class RayInitPlan:
    """How the driver process should initialize or connect to Ray."""

    should_init: bool
    init_kwargs: Mapping[str, Any]
    runtime: DistributedRuntimeContext
    source: str


def resolve_distributed_runtime(
    *,
    env: Mapping[str, str] | None = None,
    head_host: str | None = None,
    head_port: int = 6379,
    dashboard_port: int = 8265,
) -> DistributedRuntimeContext:
    """Resolve one distributed runtime context from local or Slurm env vars."""
    values = dict(os.environ if env is None else env)
    hostname = (
        values.get("SLURMD_NODENAME")
        or values.get("HOSTNAME")
        or values.get("COMPUTERNAME")
        or socket.gethostname()
    )
    num_nodes = int(values.get("SLURM_JOB_NUM_NODES", "1") or "1")
    node_rank = int(values.get("SLURM_NODEID", "0") or "0")
    resolved_head_host = (
        head_host
        or values.get("SWMM_PILOT_RAY_HEAD_HOST")
        or (hostname if node_rank == 0 else None)
    )

    if num_nodes <= 1:
        return DistributedRuntimeContext(
            role="standalone",
            num_nodes=1,
            node_rank=0,
            hostname=hostname,
            head_host=resolved_head_host or hostname,
            head_port=int(head_port),
            dashboard_port=int(dashboard_port),
            scheduler_job_id=values.get("SLURM_JOB_ID"),
            scheduler_task_id=values.get("SLURM_ARRAY_TASK_ID"),
        )

    role: NodeRole = "head" if node_rank == 0 else "worker"
    return DistributedRuntimeContext(
        role=role,
        num_nodes=num_nodes,
        node_rank=node_rank,
        hostname=hostname,
        head_host=resolved_head_host,
        head_port=int(head_port),
        dashboard_port=int(dashboard_port),
        scheduler_job_id=values.get("SLURM_JOB_ID"),
        scheduler_task_id=values.get("SLURM_ARRAY_TASK_ID"),
    )


def resolve_ray_init_plan(
    *,
    env: Mapping[str, str] | None = None,
    address: str | None = None,
    head_host: str | None = None,
    head_port: int | None = None,
    dashboard_port: int | None = None,
) -> RayInitPlan:
    """Resolve whether the current driver should connect to an existing Ray cluster."""
    values = dict(os.environ if env is None else env)
    resolved_head_port = int(
        head_port if head_port is not None else values.get("SWMM_PILOT_RAY_HEAD_PORT", 6379)
    )
    resolved_dashboard_port = int(
        dashboard_port
        if dashboard_port is not None
        else values.get("SWMM_PILOT_RAY_DASHBOARD_PORT", 8265)
    )
    runtime = resolve_distributed_runtime(
        env=values,
        head_host=head_host,
        head_port=resolved_head_port,
        dashboard_port=resolved_dashboard_port,
    )
    auto_init_value = str(values.get("SWMM_PILOT_AUTO_RAY_INIT", "1")).strip().lower()
    if auto_init_value in {"0", "false", "no", "off"}:
        return RayInitPlan(
            should_init=False,
            init_kwargs={},
            runtime=runtime,
            source="disabled",
        )
    explicit_address = (
        address
        or values.get("SWMM_PILOT_RAY_ADDRESS")
        or values.get("RAY_ADDRESS")
    )
    if explicit_address:
        return RayInitPlan(
            should_init=True,
            init_kwargs={"address": str(explicit_address)},
            runtime=runtime,
            source="explicit_address",
        )
    if not runtime.is_distributed:
        return RayInitPlan(
            should_init=False,
            init_kwargs={},
            runtime=runtime,
            source="standalone",
        )
    if runtime.ray_address is None:
        raise ValueError("Distributed runtime requires a Ray head address.")
    return RayInitPlan(
        should_init=True,
        init_kwargs={"address": runtime.ray_address},
        runtime=runtime,
        source="distributed_runtime",
    )


def build_ray_start_command(
    runtime: DistributedRuntimeContext,
    *,
    num_cpus: int | None = None,
    num_gpus: float | None = None,
    block: bool = True,
) -> list[str]:
    """Build the `ray start` command for one runtime role."""
    if runtime.role == "standalone":
        return []

    if runtime.role == "worker" and not runtime.head_host:
        raise ValueError("Worker runtime requires an explicit head_host.")

    command = ["ray", "start"]
    if runtime.role == "head":
        command.extend(
            [
                "--head",
                f"--node-ip-address={runtime.head_host or runtime.hostname}",
                f"--port={runtime.head_port}",
                "--dashboard-host=0.0.0.0",
                f"--dashboard-port={runtime.dashboard_port}",
            ]
        )
    else:
        command.append(f"--address={runtime.ray_address}")

    if num_cpus is not None:
        command.append(f"--num-cpus={int(num_cpus)}")
    if num_gpus is not None:
        command.append(f"--num-gpus={float(num_gpus)}")
    if block:
        command.append("--block")
    return command


def build_ray_init_kwargs(runtime: DistributedRuntimeContext) -> dict[str, str]:
    """Return the `ray.init(...)` kwargs for the driver process."""
    if runtime.role == "standalone":
        return {}
    if runtime.ray_address is None:
        raise ValueError("Distributed runtime requires a Ray head address.")
    return {"address": runtime.ray_address}


def ensure_ray_initialized(
    *,
    env: Mapping[str, str] | None = None,
    address: str | None = None,
    head_host: str | None = None,
    head_port: int | None = None,
    dashboard_port: int | None = None,
) -> RayInitPlan:
    """Connect the driver process to Ray when the environment indicates a cluster."""
    plan = resolve_ray_init_plan(
        env=env,
        address=address,
        head_host=head_host,
        head_port=head_port,
        dashboard_port=dashboard_port,
    )
    if not plan.should_init:
        return plan
    import ray

    if ray.is_initialized():
        return plan
    ray.init(ignore_reinit_error=True, **dict(plan.init_kwargs))
    return plan
