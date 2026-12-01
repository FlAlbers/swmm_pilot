"""Shared RLlib/Tune runtime helpers for SWMM training backends."""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from swmm_pilot._json import _write_json
from swmm_pilot.env.support.artifacts import (
    ACTIVE_EVALUATION_ITERATION_FILENAME,
    CURRENT_ITERATION_FILENAME,
)
from swmm_pilot.swmm_input import copy_input_bundle, validate_supported_inp_overrides
from swmm_pilot.training.rllib_metrics import (
    filter_mlflow_metrics,
    filter_report_metrics,
    flatten_result_scalars,
    normalize_report_metrics,
)
from swmm_pilot.training.rllib_runtime_adapter import get_rllib_runtime_adapter
from swmm_pilot.training.tune_errors import raise_for_errored_trials
from swmm_pilot.training.distributed import ensure_ray_initialized

from .specs import TrainingRunResult


_WINDOWS_SAFE_PATH_LIMIT = 240
_RLLIB_ARTIFACT_PATH_RESERVE = 96
_VIEWER_COMMAND_TEMPLATE = (
    'python -m swmm_pilot.viewer --episode-path "<episode-base-path>" --mode mp4'
)
_PYTHON_VIEWER_COMMAND_TEMPLATE = (
    'python -m swmm_pilot.viewer --episode-path "<episode-base-path>" --mode mp4'
)


class _WorkerProgressMonitor:
    """Render per-worker SWMM heartbeat files as a live console table."""

    def __init__(
        self,
        trial_dir: str,
        *,
        total_iterations: int,
        max_env_steps: int | None = None,
        train_batch_size_per_learner: int | None = None,
        refresh_interval_s: float = 5.0,
        settle_interval_s: float = 10.0,
    ) -> None:
        self.trial_dir = Path(trial_dir)
        self.total_iterations = max(1, int(total_iterations))
        self.max_env_steps = None if max_env_steps is None else max(1, int(max_env_steps))
        self._sampled_env_steps: int | None = None
        self.train_batch_size_per_learner = (
            None
            if train_batch_size_per_learner is None
            else max(1, int(train_batch_size_per_learner))
        )
        self.refresh_interval_s = float(refresh_interval_s)
        self.settle_interval_s = float(settle_interval_s)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_printed_status_key: tuple[Any, ...] | None = None
        self._last_printed_at_monotonic: float | None = None
        self._pending_status_key: tuple[Any, ...] | None = None
        self._pending_rows: list[dict[str, Any]] | None = None
        self._pending_since_monotonic: float | None = None
        self._iteration_baseline_index: int | None = None
        self._iteration_step_baselines: dict[tuple[int, int], int] = {}

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._run,
            name="swmm-worker-progress",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self.refresh_interval_s * 2.0))
            self._thread = None
            if self._sampled_env_steps is not None:
                print(self._overall_progress_line(()), flush=True)

    def update_sampled_env_steps(self, sampled_env_steps: int | None) -> None:
        if self.max_env_steps is not None and sampled_env_steps is not None:
            self._sampled_env_steps = sampled_env_steps

    def _status_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for phase in ("train", "eval"):
            status_dir = self.trial_dir / "artifacts" / phase / "runtime_status"
            if not status_dir.exists():
                continue
            for status_path in sorted(status_dir.glob("*.json")):
                try:
                    row = json.loads(status_path.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if not isinstance(row, dict):
                    continue
                row["phase"] = phase
                rows.append(row)
        rows.sort(
            key=lambda row: (
                str(row.get("phase", "")),
                int(row.get("worker_index", 0) or 0),
                int(row.get("env_index", 0) or 0),
            )
        )
        return rows

    @staticmethod
    def _status_key(rows: Sequence[Mapping[str, Any]]) -> tuple[Any, ...]:
        """Return a stable key that changes only when heartbeat payloads change."""
        return tuple(
            (
                str(row.get("phase", "")),
                int(row.get("worker_index", 0) or 0),
                int(row.get("env_index", 0) or 0),
                int(row.get("episode_count", 0) or 0),
                str(row.get("status", "")),
                str(row.get("event_id", "")),
                str(row.get("swmm_time", "")),
                int(row.get("step_count", 0) or 0),
                int(row.get("lifetime_step_count", 0) or 0),
                row.get("progress_fraction"),
                row.get("last_update_wall_time"),
                str(row.get("error", "")),
            )
            for row in rows
        )

    @staticmethod
    def _progress_bar(fraction: Any, *, width: int = 18) -> str:
        try:
            value = float(fraction)
        except (TypeError, ValueError):
            return "." * width
        clamped = max(0.0, min(1.0, value))
        filled = int(round(clamped * width))
        return "#" * filled + "-" * (width - filled)

    def _read_current_iteration(self) -> int | None:
        marker_path = self.trial_dir / "artifacts" / "train" / CURRENT_ITERATION_FILENAME
        try:
            return int(marker_path.read_text(encoding="utf-8").strip())
        except Exception:
            return None

    @staticmethod
    def _average_episode_progress(rows: Sequence[Mapping[str, Any]]) -> float | None:
        train_fractions: list[float] = []
        fallback_fractions: list[float] = []
        for row in rows:
            fraction = row.get("progress_fraction")
            try:
                value = float(fraction)
            except (TypeError, ValueError):
                continue
            value = max(0.0, min(1.0, value))
            fallback_fractions.append(value)
            if str(row.get("phase", "")) == "train":
                train_fractions.append(value)
        selected = train_fractions if train_fractions else fallback_fractions
        if not selected:
            return None
        return float(sum(selected) / len(selected))

    @staticmethod
    def _worker_key(row: Mapping[str, Any]) -> tuple[int, int]:
        return (
            int(row.get("worker_index", 0) or 0),
            int(row.get("env_index", 0) or 0),
        )

    def _sync_iteration_step_baselines(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        current_iteration: int,
    ) -> None:
        if self.train_batch_size_per_learner is None:
            return
        if self._iteration_baseline_index == current_iteration:
            return
        baselines: dict[tuple[int, int], int] = {}
        for row in rows:
            if str(row.get("phase", "")) != "train":
                continue
            baselines[self._worker_key(row)] = int(row.get("lifetime_step_count", 0) or 0)
        self._iteration_step_baselines = baselines
        self._iteration_baseline_index = current_iteration

    def _iteration_progress(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        current_iteration: int,
    ) -> tuple[float | None, int | None]:
        if self.train_batch_size_per_learner is None:
            return self._average_episode_progress(rows), None
        self._sync_iteration_step_baselines(rows, current_iteration=current_iteration)
        sampled_steps = 0
        have_train_rows = False
        for row in rows:
            if str(row.get("phase", "")) != "train":
                continue
            have_train_rows = True
            worker_key = self._worker_key(row)
            current_steps = int(row.get("lifetime_step_count", 0) or 0)
            baseline_steps = self._iteration_step_baselines.get(worker_key, current_steps)
            sampled_steps += max(0, current_steps - baseline_steps)
        if not have_train_rows:
            return None, None
        fraction = min(1.0, sampled_steps / float(self.train_batch_size_per_learner))
        return fraction, sampled_steps

    def _overall_progress_line(self, rows: Sequence[Mapping[str, Any]]) -> str:
        current_iteration = self._read_current_iteration()
        if self.max_env_steps is not None:
            sampled_steps = self._sampled_env_steps
            iteration_text = f", iter {current_iteration}" if current_iteration is not None else ""
            if sampled_steps is None:
                return (
                    f"overall  {self._progress_bar(None, width=24)}    n/a  "
                    f"(waiting for sampled training steps{iteration_text})"
                )
            fraction = min(1.0, max(0.0, sampled_steps / self.max_env_steps))
            return (
                f"overall  {self._progress_bar(fraction, width=24)} {fraction * 100.0:5.1f}%  "
                f"({sampled_steps:,}/{self.max_env_steps:,} sampled training steps{iteration_text})"
            )
        if current_iteration is None:
            return "overall  " + self._progress_bar(None, width=24) + "  n/a"
        in_iteration_progress, sampled_steps = self._iteration_progress(
            rows,
            current_iteration=current_iteration,
        )
        completed_iterations = max(0, min(self.total_iterations, current_iteration - 1))
        in_iteration_progress = 0.0 if in_iteration_progress is None else in_iteration_progress
        total_fraction = min(
            1.0,
            max(
                0.0,
                (completed_iterations + in_iteration_progress) / float(self.total_iterations),
            ),
        )
        total_percent = f"{total_fraction * 100.0:5.1f}%"
        iteration_percent = f"{in_iteration_progress * 100.0:5.1f}%"
        sampled_fragment = ""
        if sampled_steps is not None and self.train_batch_size_per_learner is not None:
            sampled_fragment = (
                f", sampled {sampled_steps}/{self.train_batch_size_per_learner}"
            )
        return (
            f"overall  {self._progress_bar(total_fraction, width=24)} {total_percent}  "
            f"(iter {current_iteration}/{self.total_iterations}, "
            f"in-iter {iteration_percent}{sampled_fragment})"
        )

    def _render(self, rows: Sequence[Mapping[str, Any]]) -> str:
        header = (
            f"{'phase':<5}  {'worker':<6}  {'episode':>7}  {'status':<9}  {'progress':<25}  "
            f"{'swmm_time':<19}  {'step':>5}  event_id"
        )
        lines = [
            "SWMM Worker Progress",
            self._overall_progress_line(rows),
            header,
            "-" * len(header),
        ]
        if not rows:
            lines.append("(no worker heartbeats yet)")
            return "\n".join(lines)

        for row in rows:
            phase = str(row.get("phase", ""))[:5]
            worker = int(row.get("worker_index", 0) or 0)
            env_index = int(row.get("env_index", 0) or 0)
            episode_count = int(row.get("episode_count", 0) or 0)
            status = str(row.get("status", "unknown"))[:9]
            fraction = row.get("progress_fraction")
            progress_bar = self._progress_bar(fraction)
            try:
                percent = f"{float(fraction) * 100.0:5.1f}%"
            except (TypeError, ValueError):
                percent = "  n/a"
            swmm_time = str(row.get("swmm_time") or "-")[:19]
            step_count = int(row.get("step_count", 0) or 0)
            event_id = str(row.get("event_id") or "-")
            if len(event_id) > 28:
                event_id = f"{event_id[:25]}..."
            progress_text = f"{progress_bar} {percent}"
            lines.append(
                f"{phase:<5}  {f'{worker}/{env_index}':<6}  {episode_count:>7}  {status:<9}  "
                f"{progress_text:<25}  {swmm_time:<19}  {step_count:>5}  "
                f"{event_id}"
            )
        return "\n".join(lines)

    def _run(self) -> None:
        while not self._stop_event.is_set():
            rows = self._status_rows()
            if not rows and self._sampled_env_steps is None:
                self._stop_event.wait(self.refresh_interval_s)
                continue
            status_key = (self._sampled_env_steps, self._status_key(rows))
            now = time.monotonic()
            if status_key == self._last_printed_status_key:
                self._pending_status_key = None
                self._pending_rows = None
                self._pending_since_monotonic = None
            elif (
                self._last_printed_at_monotonic is None
                or (now - self._last_printed_at_monotonic) >= self.refresh_interval_s
            ):
                print(self._render(rows), flush=True)
                self._last_printed_status_key = status_key
                self._last_printed_at_monotonic = now
                self._pending_status_key = None
                self._pending_rows = None
                self._pending_since_monotonic = None
            elif status_key != self._pending_status_key:
                self._pending_status_key = status_key
                self._pending_rows = list(rows)
                self._pending_since_monotonic = now
            elif (
                self._pending_since_monotonic is not None
                and (now - self._pending_since_monotonic) >= self.settle_interval_s
                and self._pending_rows is not None
            ):
                print(self._render(self._pending_rows), flush=True)
                self._last_printed_status_key = self._pending_status_key
                self._last_printed_at_monotonic = now
                self._pending_status_key = None
                self._pending_rows = None
                self._pending_since_monotonic = None
            self._stop_event.wait(self.refresh_interval_s)


def resolve_trial_dir(default_dir: str, spec=None) -> str:
    """Resolve the stable trial dir for env artifacts when running under Tune."""
    from ray import tune

    trial_dir = default_dir
    get_context = getattr(tune, "get_context", None)
    if not callable(get_context):
        return trial_dir
    try:
        context = get_context()
        context_trial_id = getattr(context, "get_trial_id", None)
        if spec is not None and callable(context_trial_id):
            trial_id = context_trial_id()
            if trial_id:
                stable_dir = _stable_trial_dir(spec, str(trial_id))
                stable_dir.mkdir(parents=True, exist_ok=True)
                return str(stable_dir)
        context_trial_dir = getattr(context, "get_trial_dir", None)
        if callable(context_trial_dir):
            resolved_trial_dir = context_trial_dir()
            if resolved_trial_dir:
                trial_dir = resolved_trial_dir
    except Exception:
        pass
    return trial_dir


def artifact_dir(trial_dir: str, phase: str) -> str:
    """Return the per-phase artifact directory under one trial dir."""
    return os.path.join(trial_dir, "artifacts", phase)


def build_phase_env_runtime_defaults(
    *,
    trial_dir: str,
    phase: str,
    artifact_dir_fn=artifact_dir,
) -> dict[str, Any]:
    """Return shared per-phase env runtime defaults for RLlib-backed runs."""
    phase_artifact_dir = artifact_dir_fn(trial_dir, phase)
    return {
        "log_dir": phase_artifact_dir,
        "runtime_phase": phase,
        "progress_status_dir": f"{phase_artifact_dir}/runtime_status",
        "progress_heartbeat_interval_s": 30.0,
    }


def materialize_training_events_for_trial(
    spec,
    trial_dir: str,
):
    """Create trial-local scenario artifacts and return a runtime spec using them."""
    scenario_root = Path(trial_dir) / "scenario"
    train_events = _materialize_training_event_configs(
        spec.run.partition_event_configs,
        scenario_root=scenario_root,
        split="train",
    )
    eval_source = (
        spec.evaluation_partition_event_configs
        if spec.evaluation_partition_event_configs
        else spec.run.partition_event_configs
    )
    eval_events = _materialize_training_event_configs(
        eval_source,
        scenario_root=scenario_root,
        split="eval",
    )
    base_env_config = dict(spec.env_config)
    first_train_event = next(
        (event for events in train_events.values() for event in events),
        None,
    )
    if first_train_event is not None:
        base_env_config["inp_path"] = first_train_event["inp_path"]
    runtime_run = replace(spec.run, partition_event_configs=train_events)
    return replace(
        spec,
        run=runtime_run,
        env_config=base_env_config,
        evaluation_partition_event_configs=eval_events,
    )


def build_tune_callbacks(spec) -> list[Any]:
    """Build optional Ray Tune callbacks such as MLflow logging."""
    callbacks: list[Any] = []
    adapter = get_rllib_runtime_adapter(spec)
    rllib_metric_keys = adapter.curated_metric_keys(spec)
    try:
        from ray.tune.logger import CSVLoggerCallback, JsonLoggerCallback

        callbacks.extend([CSVLoggerCallback(), JsonLoggerCallback()])
    except Exception:
        pass
    tracking_uri = spec.run.context.tracking_uri
    experiment_name = spec.run.context.tracking_experiment
    if tracking_uri or experiment_name:
        try:
            from ray.air.integrations.mlflow import MLflowLoggerCallback

            class SwmmMlflowLoggerCallback(MLflowLoggerCallback):
                """MLflow callback that records local artifact pointers without uploading files."""

                def log_trial_start(self, trial) -> None:
                    if trial not in self._trial_runs:
                        tags = self.tags.copy()
                        tags["trial_name"] = str(trial)
                        run = self.mlflow_util.start_run(
                            tags=tags,
                            run_name=spec.run.context.run_id,
                        )
                        self._trial_runs[trial] = run.info.run_id

                    run_id = self._trial_runs[trial]
                    if not self.log_params_on_trial_end:
                        self.mlflow_util.log_params(run_id=run_id, params_to_log=trial.config)
                    self.mlflow_util.log_params(
                        run_id=run_id,
                        params_to_log=_build_local_artifact_pointer_params(
                            _stable_trial_dir_for_callback(spec, trial)
                        ),
                    )

                def log_trial_end(self, trial, failed: bool = False) -> None:
                    run_id = self._trial_runs[trial]
                    self.mlflow_util.log_params(
                        run_id=run_id,
                        params_to_log=_build_local_artifact_pointer_params(
                            _stable_trial_dir_for_callback(spec, trial)
                        ),
                    )
                    super().log_trial_end(trial, failed=failed)

                def log_trial_result(self, iteration: int, trial, result: dict) -> None:
                    del iteration
                    run_id = self._trial_runs[trial]
                    metrics = normalize_report_metrics(
                        result,
                        rllib_metric_keys=rllib_metric_keys,
                        episode_metric_specs=spec.episode_metric_specs,
                        evaluation_interval=spec.evaluation_interval,
                    )
                    metrics = filter_mlflow_metrics(
                        metrics,
                        log_all_event_metrics=spec.mlflow_log_all_event_metrics,
                        event_metric_allowlist=spec.mlflow_event_metric_allowlist,
                    )
                    if not metrics:
                        return
                    step = result.get("training_iteration")
                    if isinstance(step, (int, float)):
                        self.mlflow_util.log_metrics(
                            run_id=run_id,
                            metrics_to_log=metrics,
                            step=int(step),
                        )
                        return
                    self.mlflow_util.log_metrics(
                        run_id=run_id,
                        metrics_to_log=metrics,
                    )

            callbacks.append(
                SwmmMlflowLoggerCallback(
                    tracking_uri=tracking_uri,
                    experiment_name=experiment_name or spec.run.context.run_id,
                    save_artifact=False,
                )
            )
        except Exception:
            pass
    return callbacks


def build_tune_trainable(spec, *, objective_metric_key: str | None = None):
    """Return one Tune trainable closure for one structured RLlib spec."""
    from ray import tune
    from swmm_pilot.reporting import write_run_manifest

    adapter = get_rllib_runtime_adapter(spec)
    rllib_metric_keys = adapter.curated_metric_keys(spec)
    resolved_objective_metric_key = (
        str(objective_metric_key).strip() if objective_metric_key is not None else ""
    ) or None

    def trainable(config: dict[str, Any]):
        trial_dir = resolve_trial_dir(os.getcwd(), spec=spec)
        scenario_metadata = dict(spec.run.context.metadata or {})
        manifest_fields = dict(adapter.build_manifest_fields(spec))
        training_fields = dict(manifest_fields.pop("training", {}))
        write_run_manifest(
            trial_dir,
            algorithm=adapter.algorithm_label,
            run_type=adapter.run_type,
            experiment_id=spec.run.context.experiment_id,
            run_id=spec.run.context.run_id,
            framework=manifest_fields.pop("framework", spec.run.framework),
            model_hidden_layers=manifest_fields.pop("model_hidden_layers", ()),
            model_activation=manifest_fields.pop("model_activation", None),
            model_details=manifest_fields.pop("model_details", None),
            training=training_fields,
            env_config=spec.env_config,
            reward_mode=scenario_metadata.get("reward_mode"),
            reward_scale=scenario_metadata.get("reward_scale"),
            action_settings=scenario_metadata.get("action_settings"),
            multi_agent=_build_manifest_multi_agent_summary(spec, scenario_metadata),
            episode_metric_specs=[
                {
                    "info_key": item.info_key,
                    "metric_key": item.metric_key,
                    "reducer": item.reducer,
                    "default": item.default,
                }
                for item in spec.episode_metric_specs
            ],
            metadata=scenario_metadata,
            **manifest_fields,
        )
        runtime_spec = materialize_training_events_for_trial(spec, trial_dir)
        algo = None
        progress_monitor = None
        try:
            algo = adapter.build_algo(
                runtime_spec,
                trial_dir,
                artifact_dir=artifact_dir,
                infer_partition_count=_infer_partition_count,
                build_worker_event_plan_if_needed=_build_worker_event_plan_if_needed,
            )
            progress_monitor = _WorkerProgressMonitor(
                trial_dir,
                total_iterations=int(spec.run.training_iterations),
                max_env_steps=spec.run.max_env_steps,
                train_batch_size_per_learner=int(spec.run.train_batch_size_per_learner),
            )
            progress_monitor.start()
            restored_iteration = _restore_algo_checkpoint_if_present(algo)
            if restored_iteration == 0:
                initial_checkpoint_path = config.get("initial_checkpoint_path")
                if initial_checkpoint_path:
                    restored_iteration = _restore_algo_initial_checkpoint(
                        algo,
                        initial_checkpoint_path,
                    )
                    configured_checkpoint_iteration = config.get("initial_checkpoint_iteration")
                    if configured_checkpoint_iteration is not None:
                        restored_iteration = max(
                            restored_iteration,
                            int(configured_checkpoint_iteration),
                        )
            started_at = time.monotonic()
            previous_cumulative_env_steps: int | None = None
            previous_runtime_status_steps: int | None = None
            last_objective_metric_value: float | None = None
            for iteration in range(restored_iteration + 1, int(spec.run.training_iterations) + 1):
                no_sample_started_at: float | None = None
                while True:
                    _write_current_iteration_markers(trial_dir, iteration)
                    scheduled_evaluation = _is_scheduled_evaluation_iteration(spec, iteration)
                    _write_active_evaluation_marker(
                        trial_dir,
                        iteration if scheduled_evaluation else None,
                    )
                    try:
                        result = algo.train()
                    finally:
                        _write_active_evaluation_marker(trial_dir, None)
                    if _training_samples_available(
                        result,
                        previous_cumulative_env_steps=previous_cumulative_env_steps,
                        previous_runtime_status_steps=previous_runtime_status_steps,
                        trial_dir=trial_dir,
                    ):
                        break
                    now = time.monotonic()
                    if no_sample_started_at is None:
                        no_sample_started_at = now
                    if now - no_sample_started_at >= _no_sample_retry_timeout_s(spec):
                        _raise_training_samples_missing(iteration)
                    time.sleep(2.0)
                current_cumulative_env_steps = _get_cumulative_env_steps(result)
                progress_monitor.update_sampled_env_steps(current_cumulative_env_steps)
                if current_cumulative_env_steps is not None:
                    previous_cumulative_env_steps = current_cumulative_env_steps
                current_runtime_status_steps = _read_train_runtime_status_total_steps(trial_dir)
                if current_runtime_status_steps is not None:
                    previous_runtime_status_steps = current_runtime_status_steps
                checkpoint = (
                    _save_algo_checkpoint(algo, trial_dir, iteration)
                    if _should_checkpoint_iteration(spec, iteration)
                    else None
                )
                should_stop = _should_stop_after_iteration(
                    spec,
                    result,
                    started_at=started_at,
                )
                if _should_force_final_evaluation(
                    spec,
                    iteration=iteration,
                    scheduled_evaluation=scheduled_evaluation,
                    should_stop=should_stop,
                ):
                    _write_active_evaluation_marker(trial_dir, iteration)
                    try:
                        forced_evaluation = algo.evaluate()
                    finally:
                        _write_active_evaluation_marker(trial_dir, None)
                    _attach_forced_evaluation_result(result, forced_evaluation)
                metrics = filter_report_metrics(
                        result,
                        rllib_metric_keys=rllib_metric_keys,
                        episode_metric_specs=spec.episode_metric_specs,
                        evaluation_interval=spec.evaluation_interval,
                    )
                metrics, last_objective_metric_value = _ensure_tune_objective_metric(
                    metrics,
                    objective_metric_key=resolved_objective_metric_key,
                    previous_value=last_objective_metric_value,
                )
                tune.report(
                    metrics,
                    checkpoint=checkpoint,
                )
                if should_stop:
                    break
        finally:
            if progress_monitor is not None:
                progress_monitor.stop()
            if algo is not None:
                algo.stop()

    return trainable


def _ensure_tune_objective_metric(
    metrics: Mapping[str, Any],
    *,
    objective_metric_key: str | None,
    previous_value: float | None,
) -> tuple[dict[str, Any], float | None]:
    """Ensure one Tune objective key exists even between sparse evaluation iterations."""
    reported = dict(metrics)
    if not objective_metric_key:
        return reported, previous_value
    objective_value = _first_finite_metric_value(
        reported.get(objective_metric_key),
        reported.get(_fallback_objective_metric_key(objective_metric_key)),
        previous_value,
    )
    if objective_value is None:
        return reported, previous_value
    reported[objective_metric_key] = objective_value
    return reported, objective_value


def _fallback_objective_metric_key(objective_metric_key: str) -> str | None:
    if objective_metric_key.startswith("val/"):
        return f"train/{objective_metric_key[len('val/') :]}"
    if objective_metric_key.startswith("evaluation/"):
        return objective_metric_key[len("evaluation/") :]
    return None


def _first_finite_metric_value(*values: Any) -> float | None:
    for value in values:
        if value is None or isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            numeric = float(value)
            if math.isfinite(numeric):
                return numeric
            continue
        if hasattr(value, "item"):
            try:
                numeric = float(value.item())
            except Exception:
                continue
            if math.isfinite(numeric):
                return numeric
    return None


def _build_tuner(
    spec,
    *,
    initial_checkpoint_path: str | os.PathLike[str] | None,
    initial_checkpoint_iteration: int | None,
    build_tune_trainable_fn=build_tune_trainable,
    build_tune_resource_request_fn=None,
):
    """Return one Tune Tuner from the structured RLlib spec."""
    adapter = get_rllib_runtime_adapter(spec)
    adapter.validate_spec(spec, infer_partition_count=_infer_partition_count)
    os.environ.setdefault("TUNE_DISABLE_AUTO_CALLBACK_LOGGERS", "1")
    ensure_ray_initialized()
    from ray import tune

    trainable = build_tune_trainable_fn(spec)
    if build_tune_resource_request_fn is None:
        build_tune_resource_request_fn = adapter.build_resource_request
    shared_param_space = _build_shared_tune_param_space(
        spec,
        initial_checkpoint_path=initial_checkpoint_path,
        initial_checkpoint_iteration=initial_checkpoint_iteration,
    )
    return tune.Tuner(
        tune.with_resources(
            trainable,
            build_tune_resource_request_fn(
                spec,
                artifact_dir=artifact_dir,
                infer_partition_count=_infer_partition_count,
                build_worker_event_plan_if_needed=_build_worker_event_plan_if_needed,
            ),
        ),
        tune_config=build_tune_config(spec),
        param_space={
            **shared_param_space,
            **dict(adapter.build_param_space(spec)),
            **dict(spec.extra_tune_config),
        },
        run_config=build_tune_run_config(spec),
    )


def _build_shared_tune_param_space(
    spec,
    *,
    initial_checkpoint_path: str | os.PathLike[str] | None,
    initial_checkpoint_iteration: int | None,
) -> dict[str, Any]:
    """Return framework-managed Tune params shared across RLlib runtimes."""
    scenario_metadata = dict(spec.run.context.metadata or {})
    env_runner_overrides = dict(getattr(spec, "env_runner_overrides", {}) or {})
    preserve_episodes = scenario_metadata.get("preserve_episodes")
    if preserve_episodes is None:
        preserve_episodes = env_runner_overrides.get("batch_mode") == "complete_episodes"
    rollout_fragment_length = scenario_metadata.get("rollout_fragment_length")
    if rollout_fragment_length is None:
        rollout_fragment_length = env_runner_overrides.get("rollout_fragment_length")
    return {
        "experiment_id": spec.run.context.experiment_id,
        "run_id": spec.run.context.run_id,
        "training_iterations": spec.run.training_iterations,
        "train_batch_size_per_learner": spec.run.train_batch_size_per_learner,
        "requested_num_remote_workers": scenario_metadata.get("requested_num_remote_workers"),
        "resolved_num_remote_workers": scenario_metadata.get("resolved_num_remote_workers"),
        "create_local_worker": bool(spec.run.topology.create_local_worker),
        "total_rollout_workers": int(spec.run.topology.total_rollout_workers),
        "num_learners": int(spec.run.topology.num_learners),
        "num_gpus": float(spec.run.topology.num_gpus),
        "evaluation_num_env_runners": int(getattr(spec, "evaluation_num_env_runners", 0) or 0),
        "evaluation_duration": getattr(spec, "evaluation_duration", None),
        "evaluation_duration_unit": getattr(spec, "evaluation_duration_unit", None),
        "evaluation_sample_timeout_s": getattr(spec, "evaluation_sample_timeout_s", None),
        "force_final_evaluation": bool(getattr(spec, "force_final_evaluation", False)),
        "preserve_episodes": bool(preserve_episodes),
        "rollout_fragment_length": rollout_fragment_length,
        "seed": scenario_metadata.get("seed"),
        "max_env_steps": spec.run.max_env_steps,
        "max_wall_time_s": spec.run.max_wall_time_s,
        "checkpoint_frequency": spec.checkpoint_frequency,
        "checkpoint_at_end": spec.checkpoint_at_end,
        "framework": spec.run.framework,
        **_build_env_config_summary_params(spec.env_config),
        **_build_observation_normalization_params(scenario_metadata),
        **(
            {"initial_checkpoint_path": str(initial_checkpoint_path)}
            if initial_checkpoint_path is not None
            else {}
        ),
        **(
            {"initial_checkpoint_iteration": int(initial_checkpoint_iteration)}
            if initial_checkpoint_iteration is not None
            else {}
        ),
    }


def _build_env_config_summary_params(env_config: Mapping[str, Any]) -> dict[str, Any]:
    """Return compact env-config params suitable for MLflow/Tune logging."""
    observation_spec = tuple(env_config.get("observation_spec") or ())
    control_specs = tuple(env_config.get("control_specs") or ())
    return {
        "env_config/inp_path": env_config.get("inp_path"),
        "env_config/control_interval_sec": env_config.get("control_interval_sec"),
        "env_config/observation_count": len(observation_spec),
        "env_config/control_count": len(control_specs),
        "env_config/has_event_map": bool(env_config.get("event_map")),
        "env_config/has_metrics": bool(env_config.get("metrics")),
        "env_config/has_metric_reward": bool(env_config.get("metric_reward")),
    }


def _build_observation_normalization_params(
    scenario_metadata: Mapping[str, Any],
) -> dict[str, Any]:
    """Return MLflow/Tune-friendly observation-normalization params."""
    normalization = scenario_metadata.get("observation_normalization")
    if not normalization:
        return {"observation_normalization_enabled": False}
    if not isinstance(normalization, Mapping):
        return {
            "observation_normalization_enabled": True,
            "observation_normalization": json.dumps(normalization, default=str),
        }
    params: dict[str, Any] = {
        "observation_normalization_enabled": True,
        "observation_normalization": json.dumps(
            normalization,
            sort_keys=True,
            default=str,
        ),
    }
    feature_count = normalization.get("feature_count")
    if feature_count is not None:
        params["observation_normalization/feature_count"] = int(feature_count)
    transform = normalization.get("transform")
    if transform is not None:
        params["observation_normalization/transform"] = str(transform)
    for key, value in normalization.items():
        if key in {"feature_count", "transform"}:
            continue
        param_key = f"observation_normalization/{key}"
        if isinstance(value, Mapping):
            params[param_key] = json.dumps(value, sort_keys=True, default=str)
        elif isinstance(value, (list, tuple)):
            params[param_key] = json.dumps(list(value), default=str)
        else:
            params[param_key] = value
    return params


def build_tuner(
    spec,
    *,
    initial_checkpoint_path: str | os.PathLike[str] | None = None,
    initial_checkpoint_iteration: int | None = None,
):
    """Return one Tune Tuner from the structured RLlib spec."""
    return _build_tuner(
        spec,
        initial_checkpoint_path=initial_checkpoint_path,
        initial_checkpoint_iteration=initial_checkpoint_iteration,
    )


def restore_tuner(
    spec,
    restore_path: str | os.PathLike[str],
    *,
    resume_unfinished: bool = True,
    resume_errored: bool = False,
    restart_errored: bool = False,
):
    """Restore a Tune Tuner for a previous RLlib run."""
    adapter = get_rllib_runtime_adapter(spec)
    adapter.validate_spec(spec, infer_partition_count=_infer_partition_count)
    os.environ.setdefault("TUNE_DISABLE_AUTO_CALLBACK_LOGGERS", "1")
    ensure_ray_initialized()
    from ray import tune

    trainable = build_tune_trainable(spec)
    return tune.Tuner.restore(
        str(restore_path),
        trainable=tune.with_resources(
            trainable,
            adapter.build_resource_request(
                spec,
                artifact_dir=artifact_dir,
                infer_partition_count=_infer_partition_count,
                build_worker_event_plan_if_needed=_build_worker_event_plan_if_needed,
            ),
        ),
        resume_unfinished=resume_unfinished,
        resume_errored=resume_errored,
        restart_errored=restart_errored,
    )


def run_rllib_ppo_training(spec) -> tuple[Any, TrainingRunResult]:
    """Run one RLlib PPO training spec and return raw Tune plus run summaries."""
    tuner = build_tuner(spec)
    result_grid = fit_tuner_and_raise(
        tuner,
        run_label=f"{spec.run.context.experiment_id} ({spec.run.context.run_id})",
    )
    return result_grid, build_training_run_result(spec)


def run_rllib_training(spec) -> tuple[Any, TrainingRunResult]:
    """Run one RLlib training spec and return raw Tune plus run summaries."""
    tuner = build_tuner(spec)
    result_grid = fit_tuner_and_raise(
        tuner,
        run_label=f"{spec.run.context.experiment_id} ({spec.run.context.run_id})",
    )
    return result_grid, build_training_run_result(spec)


def fit_tuner_and_raise(tuner, *, run_label: str):
    """Run one Tune tuner and raise a compact error summary on trial failure."""
    result_grid = tuner.fit()
    raise_for_errored_trials(result_grid, run_label=run_label)
    return result_grid


def build_training_run_result(spec) -> TrainingRunResult:
    """Build a high-level training result summary stub from the run spec."""
    return TrainingRunResult(
        experiment_id=spec.run.context.experiment_id,
        run_id=spec.run.context.run_id,
        backend_name="rllib",
        output_dir=str(spec.run.context.output_root / spec.run.context.run_id),
        total_rollout_workers=spec.run.topology.total_rollout_workers,
        partition_count=spec.run.context.num_partitions,
        metadata={
            "scheduler_job_id": spec.run.context.scheduler_job_id,
            "scheduler_task_id": spec.run.context.scheduler_task_id,
            "partition_event_count": sum(
                len(events) for events in spec.run.partition_event_configs.values()
            ),
        },
    )


def build_tune_run_config(spec):
    """Return one Ray Tune RunConfig for the structured RLlib spec."""
    from ray import tune

    return tune.RunConfig(
        name=spec.run.context.experiment_id,
        storage_path=str(spec.run.context.output_root),
        checkpoint_config=tune.CheckpointConfig(
            num_to_keep=spec.checkpoint_num_to_keep,
        ),
        callbacks=build_tune_callbacks(spec),
    )


def build_tune_config(spec):
    """Return one TuneConfig that keeps trial directories easy to map to one run."""
    from ray import tune

    def _trial_dirname_creator(trial) -> str:
        trial_id = getattr(trial, "trial_id", "trial")
        dirname = _trial_dirname(spec, str(trial_id))
        _raise_if_windows_trial_path_too_long(spec, dirname)
        return dirname

    return tune.TuneConfig(
        trial_dirname_creator=_trial_dirname_creator,
    )


def _build_local_artifact_pointer_params(trial_local_path: str) -> dict[str, str]:
    trial_dir = Path(trial_local_path).resolve()
    train_dir = trial_dir / "artifacts" / "train"
    eval_dir = trial_dir / "artifacts" / "eval"
    progress_csv = trial_dir / "progress.csv"
    params = {
        "pointer/local_trial_dir": str(trial_dir),
        "pointer/local_train_artifact_dir": str(train_dir),
        "pointer/local_eval_artifact_dir": str(eval_dir),
        "pointer/viewer_command_template": _VIEWER_COMMAND_TEMPLATE,
        "pointer/python_viewer_command_template": _PYTHON_VIEWER_COMMAND_TEMPLATE,
    }
    if progress_csv.exists():
        params["pointer/local_progress_csv"] = str(progress_csv.resolve())
    train_episode = _first_viewer_episode_base_path(train_dir)
    if train_episode is not None:
        params["pointer/train_viewer_episode_path"] = train_episode
        params["pointer/train_viewer_command"] = _viewer_command(train_episode)
    eval_episode = _first_viewer_episode_base_path(eval_dir)
    if eval_episode is not None:
        params["pointer/eval_viewer_episode_path"] = eval_episode
        params["pointer/eval_viewer_command"] = _viewer_command(eval_episode)
    return params


def _first_viewer_episode_base_path(artifact_dir: Path) -> str | None:
    if not artifact_dir.exists():
        return None
    for out_path in sorted(artifact_dir.rglob("*.out")):
        base = out_path.with_suffix("")
        if base.with_suffix(".inp").exists():
            return str(base.resolve())
    return None


def _viewer_command(episode_base_path: str) -> str:
    return f'python -m swmm_pilot.viewer --episode-path "{episode_base_path}" --mode mp4'


def _trial_dirname(spec, trial_id: str) -> str:
    return f"{spec.run.context.run_id}_{trial_id}"


def _raise_if_windows_trial_path_too_long(
    spec,
    trial_dirname: str,
    *,
    path_limit: int | None = None,
) -> None:
    if path_limit is None:
        if os.name != "nt":
            return
        path_limit = _WINDOWS_SAFE_PATH_LIMIT
    base_dir = (spec.run.context.output_root / spec.run.context.experiment_id).resolve()
    projected_length = len(str(base_dir / trial_dirname)) + _RLLIB_ARTIFACT_PATH_RESERVE
    if projected_length <= int(path_limit):
        return
    raise OSError(
        "Ray trial path is too long for reliable Windows artifact handling "
        f"(projected {projected_length} chars): {base_dir / trial_dirname}. "
        "Move output_root closer to the drive root or shorten the experiment/run id."
    )


def _stable_trial_dir(spec, trial_id: str) -> Path:
    dirname = _trial_dirname(spec, trial_id)
    _raise_if_windows_trial_path_too_long(spec, dirname)
    return (spec.run.context.output_root / spec.run.context.experiment_id / dirname).resolve()


def _stable_trial_dir_for_callback(spec, trial) -> str:
    trial_id = getattr(trial, "trial_id", None)
    if trial_id:
        return str(_stable_trial_dir(spec, str(trial_id)))
    return str(Path(getattr(trial, "local_path", ".") or ".").resolve())


def _materialize_training_event_configs(
    partition_event_configs: Mapping[int, Sequence[Mapping[str, Any]]],
    *,
    scenario_root: Path,
    split: str,
) -> dict[int, tuple[dict[str, Any], ...]]:
    materialized: dict[int, tuple[dict[str, Any], ...]] = {}
    catalog_events: list[dict[str, Any]] = []
    for partition_index, events in partition_event_configs.items():
        materialized_events: list[dict[str, Any]] = []
        for raw_event in events:
            event = dict(raw_event)
            event_id = str(event["event_id"])
            source_input = Path(str(event["inp_path"])).resolve()
            input_overrides = dict(event.get("input_overrides") or {})
            validate_supported_inp_overrides(input_overrides)
            local_input = copy_input_bundle(source_input, scenario_root / "inputs")
            event["inp_path"] = str(local_input)
            if input_overrides:
                event["input_overrides"] = input_overrides
            else:
                event.pop("input_overrides", None)
            catalog_events.append(
                {
                    "event_id": event_id,
                    "partition_index": int(partition_index),
                    "source_input_file": source_input,
                    "inp_path": local_input,
                    "input_overrides": input_overrides,
                    "metadata": {
                        key: value
                        for key, value in event.items()
                        if key not in {"event_id", "inp_path", "input_overrides"}
                    },
                }
            )
            materialized_events.append(event)
        materialized[int(partition_index)] = tuple(materialized_events)
    _write_json(
        scenario_root / f"{split}_events.json",
        {
            "split": split,
            "events": catalog_events,
        },
    )
    return materialized


def _infer_partition_count(
    partition_event_configs: Mapping[int, Sequence[Mapping[str, Any]]],
) -> int:
    if not partition_event_configs:
        return 1
    return max(int(partition_index) for partition_index in partition_event_configs) + 1


def _build_worker_event_plan_if_needed(
    partition_event_configs: Mapping[int, Sequence[Mapping[str, Any]]],
    *,
    num_partitions: int,
    num_workers: int,
    worker_index_offset: int,
) -> dict[int, dict[str, Any]] | None:
    from .assignment import build_worker_event_plan

    partition_event_configs = dict(partition_event_configs)
    if not partition_event_configs:
        return None
    return build_worker_event_plan(
        num_partitions=int(num_partitions),
        num_workers=int(num_workers),
        partition_event_configs=partition_event_configs,
        worker_index_offset=int(worker_index_offset),
    )


def _get_cumulative_env_steps(result: Mapping[str, Any]) -> int | None:
    return _get_numeric_result_field(
        result,
        "env_runners/num_env_steps_sampled_lifetime",
        "num_env_steps_sampled_lifetime",
        "num_env_steps_sampled_total",
        "timesteps_total",
    )


def _get_iteration_env_steps(result: Mapping[str, Any]) -> int | None:
    return _get_numeric_result_field(
        result,
        "env_runners/num_env_steps_sampled",
        "num_env_steps_sampled",
        "num_env_steps_sampled_this_iter",
    )


def _get_numeric_result_field(result: Mapping[str, Any], *paths: str) -> int | None:
    flattened = {
        key: value for key, value in flatten_result_scalars(result).items()
        if key.split("/", 1)[0] not in {"evaluation", "eval", "val"}
    }
    for path in paths:
        for candidate_key in _metric_lookup_candidates(path):
            value = flattened.get(candidate_key)
            coerced_value = _coerce_finite_result_int(value)
            if coerced_value is not None:
                return coerced_value
            for raw_key, raw_value in flattened.items():
                if not raw_key.endswith(f"/{candidate_key}"):
                    continue
                coerced_value = _coerce_finite_result_int(raw_value)
                if coerced_value is not None:
                    return coerced_value
    return None


def _coerce_finite_result_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric_value):
        return None
    return int(numeric_value)


def _metric_lookup_candidates(path: str) -> tuple[str, ...]:
    leaf = path.split("/")[-1]
    if leaf == path:
        return (path,)
    return (path, leaf)


def _get_iteration_progress_units(result: Mapping[str, Any]) -> int | None:
    return _get_numeric_result_field(
        result,
        "env_runners/num_env_steps_sampled",
        "num_env_steps_sampled",
        "num_env_steps_sampled_this_iter",
        "env_runners/num_agent_steps_sampled",
        "num_agent_steps_sampled",
        "num_agent_steps_sampled_this_iter",
        "env_runners/num_episodes",
        "num_episodes",
        "episodes_this_iter",
    )


def _read_train_runtime_status_total_steps(trial_dir: str | os.PathLike[str]) -> int | None:
    status_dir = Path(trial_dir) / "artifacts" / "train" / "runtime_status"
    if not status_dir.exists():
        return None
    total_steps = 0
    found_steps = False
    for status_path in sorted(status_dir.glob("*.json")):
        try:
            payload = json.loads(status_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(payload, dict):
            continue
        lifetime_step_count = payload.get("lifetime_step_count")
        if not isinstance(lifetime_step_count, (int, float)):
            continue
        total_steps += int(lifetime_step_count)
        found_steps = True
    return total_steps if found_steps else None


def _training_samples_available(
    result: Mapping[str, Any],
    *,
    previous_cumulative_env_steps: int | None = None,
    previous_runtime_status_steps: int | None = None,
    trial_dir: str | os.PathLike[str] | None = None,
) -> bool:
    cumulative_env_steps = _get_cumulative_env_steps(result)
    if cumulative_env_steps is not None:
        if previous_cumulative_env_steps is None and cumulative_env_steps > 0:
            return True
        if (
            previous_cumulative_env_steps is not None
            and cumulative_env_steps > previous_cumulative_env_steps
        ):
            return True
    sampled_progress_units = _get_iteration_progress_units(result)
    if sampled_progress_units is not None and sampled_progress_units > 0:
        return True
    if trial_dir is not None:
        runtime_status_steps = _read_train_runtime_status_total_steps(trial_dir)
        if runtime_status_steps is not None:
            if previous_runtime_status_steps is None and runtime_status_steps > 0:
                return True
            if (
                previous_runtime_status_steps is not None
                and runtime_status_steps > previous_runtime_status_steps
            ):
                return True
    return False


def _no_sample_retry_timeout_s(spec) -> float:
    env_runner_overrides = getattr(spec, "env_runner_overrides", {}) or {}
    raw_sample_timeout = env_runner_overrides.get("sample_timeout_s")
    if raw_sample_timeout is None:
        return 300.0
    try:
        return max(30.0, float(raw_sample_timeout))
    except (TypeError, ValueError):
        return 300.0


def _raise_training_samples_missing(iteration: int) -> None:
    raise RuntimeError(
        "RLlib PPO training iteration returned no sampled environment steps "
        f"(iteration {iteration}). This usually means rollout workers timed out "
        "while resetting or stepping SwmmGym/PySWMM. Aborting instead of reporting "
        "a runtime-only Tune iteration."
    )


def _checkpoint_interval(spec) -> int:
    return max(0, int(spec.checkpoint_frequency or 0))


def _should_checkpoint_iteration(spec, iteration: int) -> bool:
    total_iterations = int(spec.run.training_iterations)
    interval = _checkpoint_interval(spec)
    if interval > 0 and iteration % interval == 0:
        return True
    return bool(spec.checkpoint_at_end) and iteration >= total_iterations


def _save_algo_checkpoint(algo, trial_dir: str, iteration: int):
    from ray import tune

    del trial_dir
    checkpoint_parent = Path(tempfile.mkdtemp(prefix=f"swmm_rllib_i{iteration:06d}_"))
    checkpoint_dir = checkpoint_parent / "ckpt"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = algo.save_to_path(checkpoint_dir)
    metadata_path = Path(checkpoint_path) / ".metadata.json"
    metadata_path.write_text(
        json.dumps({"training_iteration": int(iteration)}),
        encoding="utf-8",
    )
    checkpoint = tune.Checkpoint.from_directory(checkpoint_path)
    checkpoint.set_metadata({"training_iteration": int(iteration)})
    return checkpoint


def _write_current_iteration_markers(trial_dir: str, iteration: int) -> None:
    artifact_root = Path(trial_dir) / "artifacts"
    for partition in ("train", "eval"):
        log_dir = artifact_root / partition
        log_dir.mkdir(parents=True, exist_ok=True)
        _write_iteration_marker(
            log_dir,
            filename=CURRENT_ITERATION_FILENAME,
            value=int(iteration),
        )


def _write_active_evaluation_marker(
    trial_dir: str,
    iteration: int | None,
) -> None:
    log_dir = Path(trial_dir) / "artifacts" / "eval"
    log_dir.mkdir(parents=True, exist_ok=True)
    _write_iteration_marker(
        log_dir,
        filename=ACTIVE_EVALUATION_ITERATION_FILENAME,
        value=None if iteration is None else int(iteration),
    )


def _write_iteration_marker(
    log_dir: Path,
    *,
    filename: str,
    value: int | None,
) -> None:
    marker_path = log_dir / filename
    if value is None:
        try:
            marker_path.unlink()
        except FileNotFoundError:
            pass
        return
    marker_path.write_text(str(int(value)), encoding="utf-8")


def _is_scheduled_evaluation_iteration(spec, iteration: int) -> bool:
    evaluation_interval = int(getattr(spec, "evaluation_interval", 0) or 0)
    return evaluation_interval > 0 and int(iteration) % evaluation_interval == 0


def _should_stop_after_iteration(
    spec,
    result: Mapping[str, Any],
    *,
    started_at: float,
) -> bool:
    max_env_steps = spec.run.max_env_steps
    if max_env_steps is not None:
        sampled_env_steps = _get_cumulative_env_steps(result)
        if sampled_env_steps is not None and sampled_env_steps >= int(max_env_steps):
            return True
    max_wall_time_s = spec.run.max_wall_time_s
    if max_wall_time_s is not None and (time.monotonic() - started_at) >= float(max_wall_time_s):
        return True
    return False


def _should_force_final_evaluation(
    spec,
    *,
    iteration: int,
    scheduled_evaluation: bool,
    should_stop: bool,
) -> bool:
    if not should_stop:
        return False
    if scheduled_evaluation:
        return False
    if int(getattr(spec, "evaluation_num_env_runners", 0) or 0) <= 0:
        return False
    if int(getattr(spec, "evaluation_interval", 0) or 0) <= 0:
        return False
    return bool(getattr(spec, "force_final_evaluation", False))


def _attach_forced_evaluation_result(
    result: dict[str, Any],
    forced_evaluation: Mapping[str, Any] | None,
) -> None:
    if not forced_evaluation:
        return
    if "evaluation" in forced_evaluation and isinstance(forced_evaluation["evaluation"], Mapping):
        result["evaluation"] = dict(forced_evaluation["evaluation"])
        return
    result["evaluation"] = dict(forced_evaluation)


def _restore_algo_checkpoint_if_present(algo) -> int:
    from ray import tune

    checkpoint = tune.get_checkpoint()
    if checkpoint is None:
        return 0
    metadata = checkpoint.get_metadata() or {}
    with checkpoint.as_directory() as checkpoint_dir:
        algo.restore_from_path(checkpoint_dir)
    return max(
        int(metadata.get("training_iteration", 0) or 0),
        _get_algo_training_iteration(algo),
    )


def _infer_checkpoint_iteration(path: str | os.PathLike[str]) -> int:
    match = re.search(r"iter_(\d+)", str(path))
    if match:
        return int(match.group(1))
    match = re.search(r"checkpoint[_-](\d+)", str(path))
    if match:
        return int(match.group(1))
    return 0


def _restore_algo_initial_checkpoint(algo, checkpoint_path: str | os.PathLike[str]) -> int:
    from ray import tune

    checkpoint = tune.Checkpoint.from_directory(checkpoint_path)
    metadata = checkpoint.get_metadata() or {}
    with checkpoint.as_directory() as checkpoint_dir:
        algo.restore_from_path(checkpoint_dir)
    return max(
        int(metadata.get("training_iteration", 0) or 0),
        _infer_checkpoint_iteration(checkpoint_path),
        _get_algo_training_iteration(algo),
    )


def _get_algo_training_iteration(algo) -> int:
    """Return RLlib's restored training iteration when available."""
    for attr in ("iteration", "training_iteration", "_iteration"):
        value = getattr(algo, attr, None)
        if value is None:
            continue
        try:
            return int(value)
        except (TypeError, ValueError):
            continue
    return 0


def _build_manifest_multi_agent_summary(
    spec,
    scenario_metadata: Mapping[str, Any],
) -> dict[str, Any]:
    if not spec.multi_agent_config:
        return {
            "enabled": False,
            "agent_ids": list(scenario_metadata.get("agent_ids") or ()),
            "policy_topology": scenario_metadata.get("policy_topology"),
        }
    policies = dict(spec.multi_agent_config.get("policies") or {})
    return {
        "enabled": True,
        "agent_ids": list(scenario_metadata.get("agent_ids") or ()),
        "policy_ids": sorted(str(policy_id) for policy_id in policies.keys()),
        "policies_to_train": list(spec.multi_agent_config.get("policies_to_train") or ()),
        "count_steps_by": spec.multi_agent_config.get("count_steps_by"),
        "policy_mapping_fn": getattr(
            spec.multi_agent_config.get("policy_mapping_fn"),
            "__name__",
            str(spec.multi_agent_config.get("policy_mapping_fn")),
        ),
        "policy_topology": scenario_metadata.get("policy_topology"),
    }


__all__ = [
    "artifact_dir",
    "build_training_run_result",
    "build_tune_callbacks",
    "build_tune_config",
    "build_tune_run_config",
    "build_tune_trainable",
    "build_tuner",
    "fit_tuner_and_raise",
    "materialize_training_events_for_trial",
    "resolve_trial_dir",
    "run_rllib_training",
    "restore_tuner",
    "run_rllib_ppo_training",
]
