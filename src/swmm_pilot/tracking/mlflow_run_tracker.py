"""MLflow-backed run tracker."""

from __future__ import annotations

from typing import Mapping


class MlflowRunTracker:
    """Passive MLflow adapter that preserves internal run ids."""

    def __init__(
        self,
        *,
        tracking_uri: str | None = None,
        experiment_name: str | None = None,
        run_name: str | None = None,
    ) -> None:
        self._tracking_uri = tracking_uri
        self._experiment_name = experiment_name
        self._run_name = run_name
        self._started_run = False
        self.mlflow_run_id: str | None = None

    def _mlflow(self):
        try:
            import mlflow
        except Exception as exc:
            raise RuntimeError("MLflow is not available for MlflowRunTracker.") from exc
        return mlflow

    def start_run(
        self,
        *,
        experiment_id: str,
        run_id: str,
        tags: Mapping[str, str] | None = None,
    ) -> None:
        mlflow = self._mlflow()
        if self._tracking_uri:
            mlflow.set_tracking_uri(self._tracking_uri)
        if self._experiment_name:
            mlflow.set_experiment(self._experiment_name)

        active_run = mlflow.active_run()
        if active_run is None:
            mlflow.start_run(run_name=self._run_name or run_id)
            self._started_run = True
            active_run = mlflow.active_run()
        self.mlflow_run_id = None if active_run is None else active_run.info.run_id
        merged_tags = {
            "experiment_id": experiment_id,
            "run_id": run_id,
        }
        if tags:
            merged_tags.update({str(key): str(value) for key, value in tags.items()})
        mlflow.set_tags(merged_tags)

    def log_params(self, params: Mapping[str, object]) -> None:
        mlflow = self._mlflow()
        mlflow.log_params({str(key): value for key, value in params.items()})

    def log_tags(self, tags: Mapping[str, str]) -> None:
        mlflow = self._mlflow()
        mlflow.set_tags({str(key): str(value) for key, value in tags.items()})

    def log_metrics(self, metrics: Mapping[str, float], step: int | None = None) -> None:
        mlflow = self._mlflow()
        for key, value in metrics.items():
            mlflow.log_metric(str(key), float(value), step=step)

    def log_artifact(self, path: str) -> None:
        mlflow = self._mlflow()
        mlflow.log_artifact(path)

    def end_run(self, status: str = "FINISHED") -> None:
        if not self._started_run:
            return
        mlflow = self._mlflow()
        mlflow.end_run(status=status)
        self._started_run = False
