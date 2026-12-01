"""No-op run tracker backend."""

from __future__ import annotations

from typing import Mapping


class NullRunTracker:
    """Safe no-op tracker for local runs without external tracking."""

    def start_run(
        self,
        *,
        experiment_id: str,
        run_id: str,
        tags: Mapping[str, str] | None = None,
    ) -> None:
        del experiment_id, run_id, tags

    def log_params(self, params: Mapping[str, object]) -> None:
        del params

    def log_tags(self, tags: Mapping[str, str]) -> None:
        del tags

    def log_metrics(self, metrics: Mapping[str, float], step: int | None = None) -> None:
        del metrics, step

    def log_artifact(self, path: str) -> None:
        del path

    def end_run(self, status: str = "FINISHED") -> None:
        del status
