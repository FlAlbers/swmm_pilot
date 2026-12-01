"""Shared RLlib metric normalization and filtering helpers."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from swmm_pilot.env.env_contract import EpisodeMetricSpec, default_rllib_episode_metrics

_REPORT_METRIC_BLACKLIST = frozenset({"config", "hist_stats"})
_CURATED_RLLIB_METRIC_ALIASES: dict[str, tuple[str, ...]] = {
    "training_iteration": ("training_iteration",),
    "time_this_iter_s": ("time_this_iter_s",),
    "time_total_s": ("time_total_s",),
    "env_runners/episode_duration_sec_mean": (
        "env_runners/episode_duration_sec_mean",
        "episode_duration_sec_mean",
    ),
    "env_runners/episode_return_mean": (
        "env_runners/episode_return_mean",
        "episode_return_mean",
    ),
    "env_runners/episode_return_min": (
        "env_runners/episode_return_min",
        "episode_return_min",
    ),
    "env_runners/episode_return_max": (
        "env_runners/episode_return_max",
        "episode_return_max",
    ),
    "env_runners/episode_len_mean": ("env_runners/episode_len_mean", "episode_len_mean"),
    "env_runners/episode_len_min": ("env_runners/episode_len_min", "episode_len_min"),
    "env_runners/episode_len_max": ("env_runners/episode_len_max", "episode_len_max"),
    "env_runners/num_env_steps_sampled": (
        "env_runners/num_env_steps_sampled",
        "num_env_steps_sampled",
        "num_env_steps_sampled_this_iter",
    ),
    "env_runners/num_episodes": (
        "env_runners/num_episodes",
        "num_episodes",
        "episodes_this_iter",
    ),
    "learners/default_policy/default_optimizer_learning_rate": (
        "learners/default_policy/default_optimizer_learning_rate",
        "default_optimizer_learning_rate",
    ),
    "learners/default_policy/curr_kl_coeff": (
        "learners/default_policy/curr_kl_coeff",
        "curr_kl_coeff",
    ),
    "learners/default_policy/curr_entropy_coeff": (
        "learners/default_policy/curr_entropy_coeff",
        "curr_entropy_coeff",
    ),
    "learners/default_policy/vf_loss": ("learners/default_policy/vf_loss", "vf_loss"),
    "learners/default_policy/vf_loss_unclipped": (
        "learners/default_policy/vf_loss_unclipped",
        "vf_loss_unclipped",
    ),
    "learners/default_policy/vf_explained_var": (
        "learners/default_policy/vf_explained_var",
        "vf_explained_var",
    ),
}


ALL_CURATED_RLLIB_METRIC_KEYS = {
    "training_iteration",
    "time_this_iter_s",
    "time_total_s",
    "env_runners/episode_duration_sec_mean",
    "env_runners/episode_return_mean",
    "env_runners/episode_return_min",
    "env_runners/episode_return_max",
    "env_runners/episode_len_mean",
    "env_runners/episode_len_min",
    "env_runners/episode_len_max",
    "env_runners/num_env_steps_sampled",
    "env_runners/num_episodes",
    "learners/default_policy/default_optimizer_learning_rate",
    "learners/default_policy/curr_kl_coeff",
    "learners/default_policy/curr_entropy_coeff",
    "learners/default_policy/vf_loss",
    "learners/default_policy/vf_loss_unclipped",
    "learners/default_policy/vf_explained_var",
}

STREAMLINED_CURATED_RLLIB_METRIC_KEYS = {
    "time_this_iter_s",
    "time_total_s",
    "training_iteration",
    "env_runners/episode_duration_sec_mean",
    "env_runners/episode_return_mean",
    "env_runners/episode_return_min",
    "env_runners/episode_return_max",
    "env_runners/episode_len_mean",
    "env_runners/num_env_steps_sampled",
    "learners/default_policy/curr_kl_coeff",
    "learners/default_policy/vf_loss",
    "learners/default_policy/vf_explained_var",
}


def resolve_curated_rllib_metric_keys(
    *,
    metric_profile: str = "streamlined",
    extra_metric_aliases: Mapping[str, str] | None = None,
) -> set[str]:
    """Return the active pass-through RLlib metric keys for one training config."""
    profile = str(metric_profile or "streamlined").strip().lower()
    if profile == "full":
        metric_keys = set(ALL_CURATED_RLLIB_METRIC_KEYS)
    elif profile == "streamlined":
        metric_keys = set(STREAMLINED_CURATED_RLLIB_METRIC_KEYS)
    elif profile in {"none", "custom"}:
        metric_keys = set()
    else:
        raise ValueError(f"Unsupported metric_profile: {metric_profile!r}")
    for key, alias in dict(extra_metric_aliases or {}).items():
        if not str(key).strip():
            raise ValueError("extra_metric_aliases keys must be non-empty metric paths.")
        if not str(alias).strip():
            raise ValueError("extra_metric_aliases values must be non-empty metric aliases.")
        if str(key) != str(alias):
            raise ValueError(
                "Built-in RLlib metric renaming is no longer supported. "
                "Use identical key/value pairs to whitelist additional raw RLlib metrics, "
                "or define custom episode metrics at the env/callback source."
            )
        metric_keys.add(str(key))
    return metric_keys


def filter_report_metrics(
    result: Mapping[str, Any],
    *,
    rllib_metric_keys: Sequence[str] | None = None,
    episode_metric_specs: Sequence[EpisodeMetricSpec] | None = None,
    evaluation_interval: int | None = None,
) -> dict[str, Any]:
    """Project RLlib results into a curated tracking taxonomy."""
    metric_keys = {
        str(item) for item in (
            rllib_metric_keys
            if rllib_metric_keys is not None
            else ALL_CURATED_RLLIB_METRIC_KEYS
        )
    }
    custom_metric_keys = _custom_episode_metric_keys(episode_metric_specs)
    training_iteration = result.get("training_iteration")
    include_evaluation = True
    if evaluation_interval is not None:
        interval = int(evaluation_interval)
        include_evaluation = (
            interval > 0
            and isinstance(training_iteration, (int, float))
            and int(training_iteration) % interval == 0
        )

    flattened = flatten_result_scalars(result)
    curated: dict[str, Any] = {}
    for raw_key, value in flattened.items():
        if raw_key.startswith("evaluation/"):
            if not include_evaluation:
                continue
            base_key = raw_key[len("evaluation/") :]
            normalized_event_key = _normalize_event_metric_key(base_key)
            if normalized_event_key is not None:
                curated[_phase_metric_key(normalized_event_key, phase="val")] = value
                continue
            normalized_custom_key = _normalize_custom_metric_key(base_key, custom_metric_keys)
            if normalized_custom_key is not None:
                curated[_phase_metric_key(normalized_custom_key, phase="val")] = value
                continue
            canonical_metric_key = canonicalize_curated_rllib_metric_key(
                base_key,
                metric_keys=metric_keys,
            )
            if canonical_metric_key is not None:
                curated[f"evaluation/{canonical_metric_key}"] = value
            continue
        normalized_event_key = _normalize_event_metric_key(raw_key)
        if normalized_event_key is not None:
            curated[_phase_metric_key(normalized_event_key, phase="train")] = value
            continue
        normalized_custom_key = _normalize_custom_metric_key(raw_key, custom_metric_keys)
        if normalized_custom_key is not None:
            curated[_phase_metric_key(normalized_custom_key, phase="train")] = value
            continue
        canonical_metric_key = canonicalize_curated_rllib_metric_key(
            raw_key,
            metric_keys=metric_keys,
        )
        if canonical_metric_key is not None:
            curated[canonical_metric_key] = value
    _append_phase_event_aggregates(curated)
    return curated


def normalize_report_metrics(
    result: Mapping[str, Any],
    *,
    rllib_metric_keys: Sequence[str] | None = None,
    episode_metric_specs: Sequence[EpisodeMetricSpec] | None = None,
    evaluation_interval: int | None = None,
) -> dict[str, Any]:
    """Return curated metrics from either raw RLlib results or already-curated Tune results."""
    metric_keys = {
        str(item) for item in (
            rllib_metric_keys
            if rllib_metric_keys is not None
            else ALL_CURATED_RLLIB_METRIC_KEYS
        )
    }
    custom_metric_keys = _custom_episode_metric_keys(episode_metric_specs)
    curated = filter_report_metrics(
        result,
        rllib_metric_keys=metric_keys,
        episode_metric_specs=episode_metric_specs,
        evaluation_interval=evaluation_interval,
    )
    training_iteration = result.get("training_iteration")
    include_evaluation = True
    if evaluation_interval is not None:
        interval = int(evaluation_interval)
        include_evaluation = (
            interval > 0
            and isinstance(training_iteration, (int, float))
            and int(training_iteration) % interval == 0
        )

    for key, value in dict(result).items():
        if not _is_report_metric_scalar(value):
            continue
        canonical_metric_key = canonicalize_curated_rllib_metric_key(
            str(key),
            metric_keys=metric_keys,
        )
        if canonical_metric_key is not None:
            curated[canonical_metric_key] = value
            continue
        if include_evaluation and str(key).startswith("evaluation/"):
            base_key = str(key)[len("evaluation/") :]
            canonical_eval_metric_key = canonicalize_curated_rllib_metric_key(
                base_key,
                metric_keys=metric_keys,
            )
            if canonical_eval_metric_key is not None:
                curated[f"evaluation/{canonical_eval_metric_key}"] = value
                continue
        if str(key).startswith("train/") or (
            include_evaluation and str(key).startswith("val/")
        ):
            curated[str(key)] = value
            continue
        if str(key) in custom_metric_keys:
            curated[f"train/{key}"] = value
    return curated


def filter_mlflow_metrics(
    metrics: Mapping[str, Any],
    *,
    log_all_event_metrics: bool = False,
    event_metric_allowlist: Sequence[str] = (),
) -> dict[str, float]:
    """Filter normalized metrics before forwarding them to MLflow."""
    allowlist = {str(item) for item in event_metric_allowlist if str(item).strip()}
    filtered: dict[str, float] = {}
    for key, value in dict(metrics).items():
        if not _metric_value_is_finite(value):
            continue
        if not _should_log_event_metric_to_mlflow(
            str(key),
            log_all_event_metrics=bool(log_all_event_metrics),
            event_metric_allowlist=allowlist,
        ):
            continue
        filtered[str(key)] = float(value)
    return filtered


def _normalize_event_metric_key(raw_key: str) -> str | None:
    if raw_key.startswith("env_runners/event/"):
        return raw_key[len("env_runners/") :]
    if raw_key.startswith("event/"):
        return raw_key
    return None


def flatten_result_scalars(
    result: Mapping[str, Any],
    *,
    blacklist: set[str] | frozenset[str] = _REPORT_METRIC_BLACKLIST,
) -> dict[str, Any]:
    flattened: dict[str, Any] = {}

    def _flatten(obj: Any, prefix: str) -> None:
        if isinstance(obj, dict):
            for key, value in obj.items():
                if key in blacklist:
                    continue
                joined = f"{prefix}/{key}" if prefix else str(key)
                _flatten(value, joined)
        elif _is_report_metric_scalar(obj) or obj is None:
            if prefix:
                flattened[prefix] = obj

    _flatten(dict(result), "")
    return flattened


def canonicalize_curated_rllib_metric_key(
    raw_key: str,
    *,
    metric_keys: Sequence[str] | None = None,
) -> str | None:
    allowed_metric_keys = (
        {str(item) for item in metric_keys}
        if metric_keys is not None
        else set(ALL_CURATED_RLLIB_METRIC_KEYS)
    )
    if raw_key in allowed_metric_keys:
        return raw_key
    for canonical_key in allowed_metric_keys:
        aliases = _CURATED_RLLIB_METRIC_ALIASES.get(canonical_key, (canonical_key,))
        if _metric_key_matches_aliases(raw_key, aliases):
            return canonical_key
    return None


def _custom_episode_metric_keys(
    episode_metric_specs: Sequence[EpisodeMetricSpec] | None,
) -> set[str]:
    specs = (
        tuple(episode_metric_specs)
        if episode_metric_specs is not None
        else default_rllib_episode_metrics()
    )
    return {str(spec.metric_key) for spec in specs if str(spec.metric_key).strip()}


def _metric_key_matches_aliases(raw_key: str, aliases: Sequence[str]) -> bool:
    for alias in aliases:
        if raw_key == alias:
            return True
        if (
            "/" not in alias
            and raw_key.endswith(f"/{alias}")
            and raw_key.startswith(
                (
                    "env_runners/",
                    "sampler/",
                    "sampler_results/",
                    "learners/",
                    "learner_results/",
                )
            )
        ):
            return True
    return False


def _normalize_custom_metric_key(raw_key: str, custom_metric_keys: set[str]) -> str | None:
    if raw_key.startswith("env_runners/"):
        candidate = raw_key[len("env_runners/") :]
        if candidate in custom_metric_keys:
            return candidate
    if raw_key in custom_metric_keys:
        return raw_key
    return None


def _phase_metric_key(event_metric_key: str, *, phase: str) -> str:
    return f"{phase}/{event_metric_key}"


def _append_phase_event_aggregates(curated: dict[str, Any]) -> None:
    grouped_values: dict[tuple[str, str], list[float]] = {}
    event_ids_seen_by_phase: dict[str, set[str]] = {}
    for key, value in tuple(curated.items()):
        if not _metric_value_is_finite(value):
            continue
        parts = key.split("/")
        if len(parts) < 4 or parts[1] != "event":
            continue
        phase = parts[0]
        event_ids_seen_by_phase.setdefault(phase, set()).add(parts[2])
        metric_name = "/".join(parts[3:])
        grouped_values.setdefault((phase, metric_name), []).append(float(value))
    for (phase, metric_name), values in grouped_values.items():
        if not values:
            continue
        total = float(sum(values))
        curated[f"{phase}/aggregate/{metric_name}_sum"] = total
        curated[f"{phase}/aggregate/{metric_name}_mean"] = total / float(len(values))
        curated[f"{phase}/aggregate/{metric_name}_min"] = min(values)
        curated[f"{phase}/aggregate/{metric_name}_max"] = max(values)
    for phase, event_ids_seen in event_ids_seen_by_phase.items():
        if event_ids_seen:
            curated[f"{phase}/aggregate/num_events"] = len(event_ids_seen)


def _metric_value_is_finite(value: Any) -> bool:
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def _is_report_metric_scalar(value: Any) -> bool:
    try:
        return np.isscalar(value) and not isinstance(value, (str, bytes, bool))
    except Exception:
        return False


def _should_log_event_metric_to_mlflow(
    metric_key: str,
    *,
    log_all_event_metrics: bool,
    event_metric_allowlist: set[str],
) -> bool:
    if "/event/" not in metric_key:
        return True
    if log_all_event_metrics:
        return True
    return metric_key in event_metric_allowlist


__all__ = [
    "ALL_CURATED_RLLIB_METRIC_KEYS",
    "STREAMLINED_CURATED_RLLIB_METRIC_KEYS",
    "canonicalize_curated_rllib_metric_key",
    "filter_mlflow_metrics",
    "filter_report_metrics",
    "flatten_result_scalars",
    "normalize_report_metrics",
    "resolve_curated_rllib_metric_keys",
]
