"""Concrete backend adapters used by the orchestration package."""

from .adapter_base import ExecutionAdapter, ExecutionResult
from .direct_executor import (
    DirectExecutorAdapter,
    DirectExecutorConfig,
    DirectExecutorIdentity,
    DirectExecutorJob,
    DirectExecutorJobResult,
    DirectExecutorRunResult,
)

__all__ = [
    "ExecutionAdapter",
    "ExecutionResult",
    "DirectExecutorAdapter",
    "DirectExecutorConfig",
    "DirectExecutorIdentity",
    "DirectExecutorJob",
    "DirectExecutorRunResult",
    "DirectExecutorJobResult",
]
