from __future__ import annotations

"""Unit tests for run-tracker adapters.

These tests cover the null tracker no-op behavior and the MLflow adapter's
translation from internal run metadata to backend logging calls.
"""

import sys
from types import SimpleNamespace

from swmm_pilot.tracking import MlflowRunTracker, NullRunTracker


class _FakeMlflow:
    def __init__(self) -> None:
        self.tags = {}
        self.params = {}
        self.metrics = []
        self.artifacts = []
        self._active_run = None
        self.tracking_uri = None
        self.experiment_name = None
        self.ended_status = None

    def set_tracking_uri(self, uri: str) -> None:
        self.tracking_uri = uri

    def set_experiment(self, name: str) -> None:
        self.experiment_name = name

    def active_run(self):
        return self._active_run

    def start_run(self, run_name: str | None = None) -> None:
        del run_name
        self._active_run = SimpleNamespace(info=SimpleNamespace(run_id="mlflow-backend-id"))

    def set_tags(self, tags) -> None:
        self.tags.update(tags)

    def log_params(self, params) -> None:
        self.params.update(params)

    def log_metric(self, key: str, value: float, step: int | None = None) -> None:
        self.metrics.append((key, value, step))

    def log_artifact(self, path: str) -> None:
        self.artifacts.append(path)

    def end_run(self, status: str = "FINISHED") -> None:
        self.ended_status = status
        self._active_run = None


def test_null_run_tracker_is_safe_for_all_calls() -> None:
    # The null tracker should accept the full tracker API without side effects.
    tracker = NullRunTracker()

    tracker.start_run(experiment_id="exp", run_id="run", tags={"a": "b"})
    tracker.log_params({"alpha": 1})
    tracker.log_tags({"beta": "two"})
    tracker.log_metrics({"reward": 1.5}, step=1)
    tracker.log_artifact("artifact.txt")
    tracker.end_run(status="FAILED")


def test_mlflow_run_tracker_keeps_internal_run_id_separate(monkeypatch) -> None:
    # The MLflow tracker should keep internal run ids distinct from backend ids.
    fake_mlflow = _FakeMlflow()
    monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)

    tracker = MlflowRunTracker(
        tracking_uri="file:/tmp/mlruns",
        experiment_name="swmm-tests",
        run_name="debug-run",
    )

    tracker.start_run(
        experiment_id="exp_001",
        run_id="internal_run_001",
        tags={"partition_index": "0"},
    )
    tracker.log_params({"episodes": 4})
    tracker.log_metrics({"reward_mean": 2.5})
    tracker.log_artifact("artifact.txt")
    tracker.end_run()

    assert tracker.mlflow_run_id == "mlflow-backend-id"
    assert fake_mlflow.tags["experiment_id"] == "exp_001"
    assert fake_mlflow.tags["run_id"] == "internal_run_001"
    assert fake_mlflow.tags["partition_index"] == "0"
    assert fake_mlflow.params["episodes"] == 4
    assert fake_mlflow.metrics == [("reward_mean", 2.5, None)]
    assert fake_mlflow.artifacts == ["artifact.txt"]
    assert fake_mlflow.ended_status == "FINISHED"
