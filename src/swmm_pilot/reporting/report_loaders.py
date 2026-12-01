"""Structured data loaders for report generation."""

from __future__ import annotations

import csv
import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

from swmm_pilot._json import _write_json

from .report_models import CheckpointMetricRecord, EventSeriesArtifact, ReportBlockSpec, RunSummaryData


DEFAULT_TIME_COLUMN = "swmm_time"
EPISODE_PATTERN = re.compile(r"_ep(\d+)_", re.IGNORECASE)
EVENT_TIMESTAMP_PATTERN = re.compile(r"(\d{8}_\d{4})")


def load_run_manifest(run_root: Path) -> dict[str, Any]:
    """Load the required run manifest for one report root."""
    manifest_path = run_root / "run_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Missing run manifest: {manifest_path}. Reports require a structured manifest."
        )
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def load_report_spec(spec_path: str | Path) -> dict[str, Any]:
    """Load one saved JSON report spec."""
    path = Path(spec_path).resolve()
    return json.loads(path.read_text(encoding="utf-8"))


def write_report_spec(
    path: Path,
    *,
    run_root: Path,
    output_dir: Path,
    primary_label: str,
    baseline_run: Path | None,
    baseline_label: str,
    blocks: Sequence[ReportBlockSpec],
    plot_style: Mapping[str, Any] | None = None,
) -> Path:
    """Persist one report spec JSON file."""
    payload = {
        "run_root": str(run_root),
        "output_dir": str(output_dir),
        "primary_label": primary_label,
        "baseline_run": str(baseline_run) if baseline_run is not None else None,
        "baseline_label": baseline_label,
        "plot_style": dict(plot_style or {}),
        "blocks": [
            {"block_type": spec.block_type, "params": dict(spec.params)}
            for spec in blocks
        ],
    }
    _write_json(path, payload)
    return path


def load_run_summary_data(run_root: Path, manifest: Mapping[str, Any]) -> RunSummaryData:
    """Build structured summary data from the manifest plus progress rows."""
    progress_rows = read_csv_rows(run_root / "progress.csv")
    last_progress = progress_rows[-1] if progress_rows else {}
    training = dict(manifest.get("training") or {})
    env_config = dict(manifest.get("env_config") or {})
    return RunSummaryData(
        algorithm=manifest.get("algorithm"),
        framework=manifest.get("framework"),
        model_hidden_layers=_nested_get(manifest, "model", "hidden_layers"),
        model_activation=_nested_get(manifest, "model", "activation"),
        model_details=dict(_nested_get(manifest, "model", "details") or {}),
        experiment_id=manifest.get("experiment_id"),
        run_id=manifest.get("run_id"),
        training_iterations_target=_coerce_int(training.get("training_iterations")),
        training_iteration_last=_coerce_int(last_progress.get("training_iteration")),
        train_batch_size_per_learner=_coerce_int(training.get("train_batch_size_per_learner")),
        minibatch_size=_coerce_int(training.get("minibatch_size")),
        num_epochs=_coerce_int(training.get("num_epochs")),
        training_details={
            str(key): value
            for key, value in training.items()
            if key
            not in {
                "training_iterations",
                "train_batch_size_per_learner",
                "minibatch_size",
                "num_epochs",
            }
        },
        control_interval_sec=_coerce_int(env_config.get("control_interval_sec")),
        reward_mode=manifest.get("reward_mode"),
        reward_scale=_coerce_float(manifest.get("reward_scale")),
        reward_fn=_string_or_none(manifest.get("reward_fn")),
        observation_spec_rows=tuple(manifest.get("observation_spec_rows") or ()),
        control_specs=tuple(manifest.get("control_specs") or ()),
        action_settings=dict(manifest.get("action_settings") or {}),
        multi_agent=dict(manifest.get("multi_agent") or {}),
    )


def read_csv_rows(path: Path) -> list[dict[str, Any]]:
    """Read rows from a CSV file, returning an empty list when missing."""
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as fp:
        return [dict(row) for row in csv.DictReader(fp)]


def load_checkpoint_metric_records(run_root: Path, *, metric: str) -> list[CheckpointMetricRecord]:
    """Load per-iteration metric records from a Tune result.json file."""
    result_path = run_root / "result.json"
    if not result_path.exists():
        return []
    records: list[CheckpointMetricRecord] = []
    with result_path.open(encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            value = row.get(metric)
            if not is_finite(value):
                continue
            checkpoint_dir_name = str(row.get("checkpoint_dir_name") or "")
            checkpoint_path = (
                str((run_root / checkpoint_dir_name).resolve()) if checkpoint_dir_name else ""
            )
            records.append(
                CheckpointMetricRecord(
                    training_iteration=int(row.get("training_iteration") or 0),
                    metric=metric,
                    metric_value=float(value),
                    checkpoint_dir_name=checkpoint_dir_name,
                    checkpoint_path=checkpoint_path,
                    aux_metrics={
                        "episode_return_mean": row.get("evaluation/env_runners/episode_return_mean"),
                    },
                )
            )
    records.sort(key=lambda item: (float(item.metric_value), int(item.training_iteration)))
    return records


def load_event_metric_rows(
    root: Path,
    *,
    metric_column: str,
    dataset_label: str,
    table_path: str | Path,
    event_id_column: str = "event_id",
) -> list[dict[str, Any]]:
    """Load a generic event-summary table for comparisons."""
    path = root / Path(table_path)
    if not path.exists():
        raise FileNotFoundError(f"Missing event metrics table: {path}")
    rows = []
    for row in read_csv_rows(path):
        if event_id_column not in row or metric_column not in row:
            continue
        rows.append(
            {
                "dataset": dataset_label,
                "event_id": row.get(event_id_column),
                "metric_value": _coerce_float(row.get(metric_column)),
                "source_path": str(path),
            }
        )
    return rows


def load_event_series_artifact(
    root: Path,
    *,
    event_id: str,
    label: str,
    artifact_subdir: str = "artifacts/eval",
    time_column: str = DEFAULT_TIME_COLUMN,
    value_column: str,
    delta_column: str | None = None,
) -> EventSeriesArtifact:
    """Load one event-scoped CSV artifact by event id and required columns."""
    required_columns = [time_column, value_column]
    if delta_column:
        required_columns.append(delta_column)
    csv_path = pick_event_csv(
        root,
        event_id=event_id,
        artifact_subdir=artifact_subdir,
        required_columns=tuple(required_columns),
    )
    rows = tuple(read_csv_rows(csv_path))
    if not rows:
        raise ValueError(f"No rows found in {csv_path}")
    return EventSeriesArtifact(
        label=label,
        source_path=csv_path,
        event_id=event_id,
        rows=rows,
        time_column=time_column,
        value_column=value_column,
        delta_column=delta_column,
    )


def pick_event_csv(
    root: Path,
    *,
    event_id: str,
    artifact_subdir: str,
    required_columns: Sequence[str],
) -> Path:
    """Resolve the newest matching event CSV with the required columns."""
    search_root = root / Path(artifact_subdir)
    match_tokens = _event_match_tokens(event_id)
    matches = sorted(
        (
            path
            for path in search_root.rglob("*.csv")
            if _event_path_matches(path, match_tokens) and csv_has_required_columns(path, required_columns)
        ),
        key=event_csv_sort_key,
    )
    if matches:
        return matches[-1]
    fallback_matches = sorted(
        (
            path
            for path in root.rglob("*.csv")
            if _event_path_matches(path, match_tokens) and csv_has_required_columns(path, required_columns)
        ),
        key=event_csv_sort_key,
    )
    if fallback_matches:
        return fallback_matches[-1]
    raise FileNotFoundError(f"No event csv found for {event_id!r} under {root}")


def event_csv_sort_key(path: Path) -> tuple[int, str]:
    """Sort event logs by episode index then file name."""
    match = EPISODE_PATTERN.search(path.name)
    episode_index = int(match.group(1)) if match is not None else -1
    return episode_index, path.name.lower()


def _event_match_tokens(event_id: str) -> tuple[str, ...]:
    """Return robust event-id match tokens for differently shaped artifacts."""
    normalized = str(event_id).strip().lower()
    tokens: list[str] = [normalized]
    timestamp_match = EVENT_TIMESTAMP_PATTERN.search(normalized)
    if timestamp_match is not None:
        timestamp_token = timestamp_match.group(1)
        tokens.append(timestamp_token)
        if normalized.startswith("astlingen_"):
            tokens.append(f"eval_{timestamp_token}")
        if normalized.startswith("eval_"):
            tokens.append(f"astlingen_{timestamp_token}")
    deduped: list[str] = []
    for token in tokens:
        if token and token not in deduped:
            deduped.append(token)
    return tuple(deduped)


def _event_path_matches(path: Path, match_tokens: Sequence[str]) -> bool:
    """Return whether a candidate artifact path matches any event token."""
    name = path.name.lower()
    stem = path.stem.lower()
    return any(token in name or token in stem for token in match_tokens)


def csv_has_required_columns(path: Path, required_columns: Sequence[str]) -> bool:
    """Return whether a CSV contains at least one row with all required columns."""
    rows = read_csv_rows(path)
    if not rows:
        return False
    return set(str(item) for item in required_columns).issubset(rows[0].keys())


def parse_time_or_none(value: str) -> datetime | None:
    """Parse common SWMM datetime strings, returning None when unavailable."""
    if not value:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M:%S.%f"):
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue
    return None


def is_finite(value: Any) -> bool:
    """Return whether one value is numeric and finite."""
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _nested_get(mapping: Mapping[str, Any], *keys: str) -> Any:
    value: Any = mapping
    for key in keys:
        if not isinstance(value, Mapping):
            return None
        value = value.get(key)
    return value


def _coerce_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _coerce_int(value: Any) -> int | None:
    if value in (None, ""):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _string_or_none(value: Any) -> str | None:
    if value in (None, ""):
        return None
    return str(value)
