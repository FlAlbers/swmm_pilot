"""Public orchestration entrypoints and run orchestration contracts."""

from .backends.adapter_base import ExecutionAdapter, ExecutionResult
from .backends.direct_executor import (
    DirectExecutorAdapter,
    DirectExecutorConfig,
    DirectExecutorIdentity,
    DirectExecutorJob,
    DirectExecutorJobResult,
    DirectExecutorRunResult,
)
from .event_materialization import build_execution_unit, materialize_event
from .event_partitioning import order_events_stably, select_partition
from .orchestration_models import EventSpec, ExecutionUnit, ResolvedEvent, RunSpec, SchedulerContext
from .orchestrator import RunOrchestrator, RunResult
from .scheduler_context import from_env, from_slurm_env, local_default

__all__ = [
    "ExecutionAdapter",
    "ExecutionResult",
    "EventSpec",
    "ResolvedEvent",
    "RunSpec",
    "SchedulerContext",
    "ExecutionUnit",
    "RunOrchestrator",
    "RunResult",
    "build_execution_unit",
    "materialize_event",
    "order_events_stably",
    "select_partition",
    "from_env",
    "from_slurm_env",
    "local_default",
    "DirectExecutorConfig",
    "DirectExecutorIdentity",
    "DirectExecutorJob",
    "DirectExecutorRunResult",
    "DirectExecutorJobResult",
    "DirectExecutorAdapter",
]
