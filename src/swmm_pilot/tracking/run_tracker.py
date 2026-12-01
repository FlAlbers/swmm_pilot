"""Protocol for run-level tracking backends."""

from __future__ import annotations

from typing import Mapping, Protocol


class RunTracker(Protocol):
    """Record one experiment execution and its artifacts."""

    def start_run(
        self,
        *,
        experiment_id: str,
        run_id: str,
        tags: Mapping[str, str] | None = None,
    ) -> None: ...

    def log_params(self, params: Mapping[str, object]) -> None: ...

    def log_tags(self, tags: Mapping[str, str]) -> None: ...

    def log_metrics(self, metrics: Mapping[str, float], step: int | None = None) -> None: ...

    def log_artifact(self, path: str) -> None: ...

    def end_run(self, status: str = "FINISHED") -> None: ...
