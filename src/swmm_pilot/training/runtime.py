"""Framework-facing training compilation and launch helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .rllib_runtime import build_tuner, fit_tuner_and_raise, restore_tuner
from .rllib_runtime_adapter import compile_rllib_training_spec, print_rllib_runtime_preview
from .specs import TrainingSpec


def compile_training_spec(training_spec: TrainingSpec):
    """Compile one framework-facing training spec into the active backend runtime spec."""
    return compile_rllib_training_spec(training_spec)


def prepare_training_tuner(
    training_spec: TrainingSpec,
    *,
    restore_path: str | Path | None = None,
    resume_errored: bool = False,
    restart_errored: bool = False,
    initial_checkpoint_path: str | Path | None = None,
    initial_checkpoint_iteration: int | None = None,
) -> tuple[Any, Any]:
    """Compile one training spec and return the runtime spec plus ready Tune tuner."""
    runtime_spec = compile_training_spec(training_spec)
    if restore_path is not None:
        tuner = restore_tuner(
            runtime_spec,
            restore_path,
            resume_errored=resume_errored,
            restart_errored=restart_errored,
        )
        return runtime_spec, tuner
    tuner = build_tuner(
        runtime_spec,
        initial_checkpoint_path=initial_checkpoint_path,
        initial_checkpoint_iteration=initial_checkpoint_iteration,
    )
    return runtime_spec, tuner


def run_training(
    training_spec: TrainingSpec,
    *,
    restore_path: str | Path | None = None,
    resume_errored: bool = False,
    restart_errored: bool = False,
    initial_checkpoint_path: str | Path | None = None,
    initial_checkpoint_iteration: int | None = None,
):
    """Compile and run one training spec through the active backend runtime."""
    runtime_spec, tuner = prepare_training_tuner(
        training_spec,
        restore_path=restore_path,
        resume_errored=resume_errored,
        restart_errored=restart_errored,
        initial_checkpoint_path=initial_checkpoint_path,
        initial_checkpoint_iteration=initial_checkpoint_iteration,
    )
    results = fit_tuner_and_raise(
        tuner,
        run_label=f"{runtime_spec.run.context.experiment_id} ({runtime_spec.run.context.run_id})",
    )
    return runtime_spec, results


def fit_prepared_training_tuner(runtime_spec, tuner):
    """Run one already-prepared training tuner using the default failure formatting."""
    results = fit_tuner_and_raise(
        tuner,
        run_label=f"{runtime_spec.run.context.experiment_id} ({runtime_spec.run.context.run_id})",
    )
    return runtime_spec, results


def _build_default_preview_fields(
    runtime_spec,
    *,
    restore_path: str | Path | None = None,
    initial_checkpoint_path: str | Path | None = None,
    initial_checkpoint_iteration: int | None = None,
) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "checkpoint_frequency": getattr(runtime_spec, "checkpoint_frequency", None),
        "resume_path": str(restore_path) if restore_path is not None else None,
        "initial_checkpoint_path": (
            str(initial_checkpoint_path) if initial_checkpoint_path is not None else None
        ),
        "initial_checkpoint_iteration": initial_checkpoint_iteration,
    }
    return {key: value for key, value in fields.items() if value is not None}


def print_prepared_training_preview(
    runtime_spec,
    *,
    label: str = "training",
    restore_path: str | Path | None = None,
    initial_checkpoint_path: str | Path | None = None,
    initial_checkpoint_iteration: int | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    """Print one backend-appropriate preview for an already compiled runtime spec."""
    preview_fields = _build_default_preview_fields(
        runtime_spec,
        restore_path=restore_path,
        initial_checkpoint_path=initial_checkpoint_path,
        initial_checkpoint_iteration=initial_checkpoint_iteration,
    )
    if extra:
        preview_fields.update(dict(extra))
    print_rllib_runtime_preview(runtime_spec, label=label, extra=preview_fields)


def print_training_preview(
    training_spec: TrainingSpec,
    *,
    label: str = "training",
    restore_path: str | Path | None = None,
    initial_checkpoint_path: str | Path | None = None,
    initial_checkpoint_iteration: int | None = None,
    extra: dict[str, Any] | None = None,
) -> Any:
    """Compile one training spec and print the backend-appropriate preview."""
    runtime_spec = compile_training_spec(training_spec)
    print_prepared_training_preview(
        runtime_spec,
        label=label,
        restore_path=restore_path,
        initial_checkpoint_path=initial_checkpoint_path,
        initial_checkpoint_iteration=initial_checkpoint_iteration,
        extra=extra,
    )
    return runtime_spec


def run_training_entrypoint(
    training_spec: TrainingSpec,
    *,
    restore_path: str | Path | None = None,
    resume_errored: bool = False,
    restart_errored: bool = False,
    initial_checkpoint_path: str | Path | None = None,
    initial_checkpoint_iteration: int | None = None,
    preview_label: str | None = None,
    preview_extra: dict[str, Any] | None = None,
) -> tuple[Any, Any]:
    """Prepare, preview, and run one training spec through the active backend."""
    runtime_spec, tuner = prepare_training_tuner(
        training_spec,
        restore_path=restore_path,
        resume_errored=resume_errored,
        restart_errored=restart_errored,
        initial_checkpoint_path=initial_checkpoint_path,
        initial_checkpoint_iteration=initial_checkpoint_iteration,
    )
    if preview_label is not None:
        print_prepared_training_preview(
            runtime_spec,
            label=preview_label,
            restore_path=restore_path,
            initial_checkpoint_path=initial_checkpoint_path,
            initial_checkpoint_iteration=initial_checkpoint_iteration,
            extra=preview_extra,
        )
    return fit_prepared_training_tuner(runtime_spec, tuner)


def resolve_trial_root(results) -> Path | None:
    """Return the first resolved Tune trial path, if any results exist."""
    if not results:
        return None
    first_result = results[0]
    path = getattr(first_result, "path", None)
    if not path:
        return None
    return Path(path).resolve()


def maybe_write_training_report(
    results,
    *,
    skip_report: bool,
    blocks,
    baseline_run: str | Path | None = None,
    primary_label: str | None = None,
) -> Path | None:
    """Write one run report from Tune results when requested."""
    if skip_report or not results:
        return None
    from swmm_pilot.reporting import build_run_report

    trial_root = resolve_trial_root(results)
    if trial_root is None:
        return None
    return build_run_report(
        trial_root,
        blocks=blocks,
        baseline_run=baseline_run,
        primary_label=primary_label,
    )

def build_common_training_result_fields(
    runtime_spec,
    results,
    *,
    report_path: str | Path | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return one generic result-field payload for final script output."""
    fields = {
        "run_id": runtime_spec.run.context.run_id,
        "experiment_id": runtime_spec.run.context.experiment_id,
        "total_rollout_workers": runtime_spec.run.topology.total_rollout_workers,
        "trials": len(results),
        "output_root": str(runtime_spec.run.context.output_root),
        "report_path": str(report_path) if report_path is not None else None,
    }
    if extra:
        fields.update(dict(extra))
    return fields


__all__ = [
    "build_common_training_result_fields",
    "compile_training_spec",
    "fit_prepared_training_tuner",
    "maybe_write_training_report",
    "prepare_training_tuner",
    "print_prepared_training_preview",
    "print_training_preview",
    "resolve_trial_root",
    "run_training",
    "run_training_entrypoint",
]
