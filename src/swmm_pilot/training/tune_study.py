"""Framework-facing Ray Tune study helpers built around ``TrainingSpec``."""

from __future__ import annotations

import os
import re
from dataclasses import is_dataclass, replace
from pathlib import Path
from typing import Any, Mapping

from .distributed import ensure_ray_initialized
from .rllib_runtime import (
    _build_worker_event_plan_if_needed,
    _infer_partition_count,
    artifact_dir,
    build_tune_callbacks,
    build_tune_trainable,
    fit_tuner_and_raise,
)
from .rllib_runtime_adapter import get_rllib_runtime_adapter
from .runtime import compile_training_spec, print_training_preview
from .specs import TrainingSpec, TuneSpec


_RESOURCE_STABLE_TUNE_PATHS = (
    "algorithm.",
    "sampling.",
    "evaluation.interval",
    "evaluation.force_final_evaluation",
    "training_iterations",
    "max_env_steps",
    "max_wall_time_s",
)


def materialize_tune_trial_training_spec(
    tune_spec: TuneSpec,
    overrides: Mapping[str, Any],
    *,
    trial_id: str | None = None,
) -> TrainingSpec:
    """Return one concrete training spec for one Tune trial override set."""
    validate_tune_search_space_paths(tune_spec)
    trial_training_spec = tune_spec.base
    for path, value in dict(overrides).items():
        trial_training_spec = _replace_field_path(
            trial_training_spec,
            tuple(str(path).split(".")),
            value,
        )
    resolved_trial_id = str(trial_id).strip() if trial_id is not None else ""
    if resolved_trial_id:
        trial_training_spec = replace(
            trial_training_spec,
            run=replace(
                trial_training_spec.run,
                run_id=f"{trial_training_spec.run.run_id}_{resolved_trial_id}",
            ),
            metadata={
                **dict(trial_training_spec.metadata or {}),
                "tune_trial_id": resolved_trial_id,
                "tune_overrides": _normalize_tune_metadata_value(dict(overrides)),
            },
        )
    return trial_training_spec


def validate_tune_search_space_paths(tune_spec: TuneSpec) -> None:
    """Validate that one ``TuneSpec`` only varies supported framework fields."""
    search_space = dict(tune_spec.search_space or {})
    if not search_space:
        raise ValueError("TuneSpec.search_space must not be empty.")
    for path in search_space:
        normalized = str(path).strip()
        if not normalized:
            raise ValueError("TuneSpec.search_space keys must not be empty.")
        if not _is_resource_stable_tune_path(normalized):
            raise ValueError(
                "TuneSpec currently supports only resource-stable field paths. "
                f"Unsupported path: {normalized!r}."
            )
        _validate_field_path(tune_spec.base, tuple(normalized.split(".")))


def prepare_tune_tuner(tune_spec: TuneSpec):
    """Return one Ray Tune ``Tuner`` for one framework-facing ``TuneSpec``."""
    validate_tune_search_space_paths(tune_spec)
    ensure_ray_initialized()
    from ray import tune

    base_runtime_spec = compile_training_spec(tune_spec.base)
    adapter = get_rllib_runtime_adapter(base_runtime_spec)

    def trainable(config: dict[str, Any]) -> None:
        trial_id = _resolve_current_trial_id()
        runtime_spec = compile_training_spec(
            materialize_tune_trial_training_spec(
                tune_spec,
                config,
                trial_id=trial_id,
            )
        )
        build_tune_trainable(
            runtime_spec,
            objective_metric_key=str(tune_spec.metric),
        )({})

    def _trial_dirname_creator(trial) -> str:
        trial_id = str(getattr(trial, "trial_id", "trial"))
        return f"{_slug(tune_spec.base.run.run_id, max_len=72)}_{trial_id}"

    return tune.Tuner(
        tune.with_resources(
            trainable,
            adapter.build_resource_request(
                base_runtime_spec,
                artifact_dir=artifact_dir,
                infer_partition_count=_infer_partition_count,
                build_worker_event_plan_if_needed=_build_worker_event_plan_if_needed,
            ),
        ),
        tune_config=tune.TuneConfig(
            metric=str(tune_spec.metric),
            mode=str(tune_spec.mode),
            num_samples=int(tune_spec.num_samples),
            scheduler=tune_spec.scheduler,
            search_alg=tune_spec.search_alg,
            max_concurrent_trials=tune_spec.max_concurrent_trials,
            trial_dirname_creator=_trial_dirname_creator,
        ),
        param_space=dict(tune_spec.search_space),
        run_config=tune.RunConfig(
            name=str(tune_spec.name or f"{tune_spec.base.run.experiment_id}_tune"),
            storage_path=str(tune_spec.base.run.resolved_output_root),
            callbacks=build_tune_callbacks(base_runtime_spec),
        ),
    )


def run_tune(
    tune_spec: TuneSpec,
    *,
    run_label: str | None = None,
):
    """Run one Tune study and return the Ray ``ResultGrid``."""
    tuner = prepare_tune_tuner(tune_spec)
    return fit_tuner_and_raise(
        tuner,
        run_label=run_label or str(tune_spec.name or tune_spec.base.run.experiment_id),
    )


def run_tune_entrypoint(
    tune_spec: TuneSpec,
    *,
    preview_label: str | None = None,
    preview_extra: Mapping[str, Any] | None = None,
):
    """Preview and run one framework-facing Tune study."""
    if preview_label is not None:
        search_space = dict(tune_spec.search_space)
        print_training_preview(
            tune_spec.base,
            label=preview_label,
            extra={
                "tune_study_name": tune_spec.name,
                "tune_metric": tune_spec.metric,
                "tune_mode": tune_spec.mode,
                "tune_num_samples": tune_spec.num_samples,
                "tune_search_space_keys": tuple(search_space.keys()),
                "tune_search_space_values": {
                    key: repr(value) for key, value in search_space.items()
                },
                **dict(preview_extra or {}),
            },
        )
    return run_tune(
        tune_spec,
        run_label=str(preview_label or tune_spec.name or tune_spec.base.run.experiment_id),
    )


def _replace_field_path(root: Any, parts: tuple[str, ...], value: Any):
    if not parts:
        raise ValueError("Field path must contain at least one segment.")
    if not is_dataclass(root):
        raise ValueError(
            f"Cannot apply nested Tune override to non-dataclass root {type(root).__name__}."
        )
    field_name = parts[0]
    if not hasattr(root, field_name):
        raise ValueError(f"Unknown Tune field path segment {field_name!r}.")
    if len(parts) == 1:
        return replace(root, **{field_name: value})
    child = getattr(root, field_name)
    if not is_dataclass(child):
        raise ValueError(
            "Tune override path can only descend through dataclass fields. "
            f"Field {field_name!r} on {type(root).__name__} is not a dataclass."
        )
    return replace(
        root,
        **{field_name: _replace_field_path(child, parts[1:], value)},
    )


def _validate_field_path(root: Any, parts: tuple[str, ...]) -> None:
    if not parts:
        raise ValueError("Field path must contain at least one segment.")
    if not is_dataclass(root):
        raise ValueError(
            f"Cannot validate Tune field path against non-dataclass {type(root).__name__}."
        )
    field_name = parts[0]
    if not hasattr(root, field_name):
        raise ValueError(f"Unknown Tune field path segment {field_name!r}.")
    if len(parts) == 1:
        return
    child = getattr(root, field_name)
    if not is_dataclass(child):
        raise ValueError(
            "Tune field path can only descend through dataclass fields. "
            f"Field {field_name!r} on {type(root).__name__} is not a dataclass."
        )
    _validate_field_path(child, parts[1:])


def _normalize_tune_metadata_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _normalize_tune_metadata_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize_tune_metadata_value(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def _is_resource_stable_tune_path(path: str) -> bool:
    return any(
        path == prefix or path.startswith(prefix)
        for prefix in _RESOURCE_STABLE_TUNE_PATHS
    )


def _resolve_current_trial_id() -> str | None:
    try:
        from ray import tune

        context = tune.get_context()
        getter = getattr(context, "get_trial_id", None)
        if callable(getter):
            trial_id = getter()
            if trial_id:
                return str(trial_id)
    except Exception:
        pass
    cwd_name = Path(os.getcwd()).name.strip()
    return cwd_name or None


def _slug(value: str, *, max_len: int) -> str:
    compact = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value).strip()).strip("._-")
    if not compact:
        return "trial"
    if len(compact) <= max_len:
        return compact
    return compact[:max_len].rstrip("._-") or "trial"


__all__ = [
    "materialize_tune_trial_training_spec",
    "prepare_tune_tuner",
    "run_tune",
    "run_tune_entrypoint",
    "validate_tune_search_space_paths",
]
