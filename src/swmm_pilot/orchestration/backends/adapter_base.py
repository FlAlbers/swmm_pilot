"""Execution-adapter interfaces and result models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence


@dataclass(frozen=True)
class ExecutionResult:
    """Normalized result returned by one execution backend."""

    backend_name: str
    output_dir: str
    status: str = "FINISHED"
    artifact_paths: Sequence[str] = field(default_factory=tuple)
    metrics: Mapping[str, float | int | None] = field(default_factory=dict)
    raw_result: Any = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


class ExecutionAdapter(Protocol):
    """Protocol implemented by one run execution backend."""

    backend_name: str

    def execute(
        self,
        *,
        spec: Any,
        run_id: str,
        scheduler_context: Any,
        execution_units: Sequence[Any],
    ) -> ExecutionResult:
        """Realize one orchestrated run through this backend."""
