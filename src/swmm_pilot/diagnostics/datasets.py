"""Load run-level diagnostics datasets from generated CSV artifacts."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Any, Iterable, Mapping, Sequence


_SUMMARY_FILENAMES = {"episode_summary.csv", "episode_summaries.csv"}


@dataclass(frozen=True)
class EpisodeStepSeries:
    """Step-level rows for one event or episode."""

    dataset_label: str
    event_id: str
    source_path: Path
    rows: tuple[dict[str, Any], ...]

    def numeric_values(self, metric: str) -> list[float]:
        """Return finite numeric values for one step-level metric."""
        values: list[float] = []
        for row in self.rows:
            value = _coerce_float(row.get(metric))
            if value is not None:
                values.append(value)
        return values


@dataclass(frozen=True)
class RunDataset:
    """Episode summaries and step-log pointers for one model, run, or baseline."""

    label: str
    root: Path
    summaries: tuple[dict[str, Any], ...]
    step_log_paths: Mapping[str, Path] = field(default_factory=dict)

    @property
    def episode_count(self) -> int:
        """Return the number of loaded episode summaries."""
        return len(self.summaries)

    def numeric_values(self, metric: str) -> list[float]:
        """Return finite numeric summary values for one metric."""
        values: list[float] = []
        for row in self.summaries:
            value = _coerce_float(row.get(metric))
            if value is not None:
                values.append(value)
        return values

    def metric_mean(self, metric: str) -> float | None:
        """Return the mean value for one metric, or ``None`` when unavailable."""
        values = self.numeric_values(metric)
        if not values:
            return None
        return sum(values) / len(values)


def summarize_datasets(datasets: Sequence[RunDataset], metrics: Sequence[str]) -> list[dict[str, Any]]:
    """Build run-level summary statistics for each dataset and metric."""
    rows: list[dict[str, Any]] = []
    for dataset in datasets:
        for metric in metrics:
            values = dataset.numeric_values(metric)
            if not values:
                continue
            rows.append(
                {
                    "dataset": dataset.label,
                    "metric": metric,
                    "count": len(values),
                    "mean": sum(values) / len(values),
                    "median": median(values),
                    "min": min(values),
                    "max": max(values),
                }
            )
    return rows


def write_summary_table(
    datasets: Sequence[RunDataset],
    output_path: str | Path,
    metrics: Sequence[str],
) -> Path:
    """Write run-level summary statistics to a CSV file."""
    rows = summarize_datasets(datasets, metrics)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["dataset", "metric", "count", "mean", "median", "min", "max"]
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def load_run_datasets(paths: Sequence[str | Path], labels: Sequence[str] | None = None) -> list[RunDataset]:
    """Load multiple datasets for comparative diagnostics."""
    if labels is not None and len(labels) != len(paths):
        raise ValueError("labels must match the number of paths")
    return [
        load_run_dataset(path, label=labels[index] if labels is not None else None)
        for index, path in enumerate(paths)
    ]


def load_run_dataset(path: str | Path, label: str | None = None) -> RunDataset:
    """Load one run directory or summary CSV as a diagnostics dataset.

    Supported inputs are:

    - a direct executor run directory containing ``aggregate/episode_summaries.csv``
    - a directory containing per-job ``episode_summary.csv`` files
    - a direct path to either summary CSV format
    """
    root = Path(path)
    summary_paths = _resolve_summary_paths(root)
    summaries: list[dict[str, Any]] = []
    for summary_path in summary_paths:
        rows = _read_csv_rows(summary_path)
        for row in rows:
            summaries.append(_normalize_summary_row(row, summary_path))
    step_log_paths = _discover_step_logs(root, summaries)
    dataset_label = label or _default_label(root)
    return RunDataset(
        label=dataset_label,
        root=root,
        summaries=tuple(summaries),
        step_log_paths=step_log_paths,
    )


def load_episode_steps(dataset: RunDataset, event_id: str) -> EpisodeStepSeries:
    """Load step-level rows for one event or episode from a dataset."""
    try:
        path = dataset.step_log_paths[event_id]
    except KeyError as exc:
        raise FileNotFoundError(
            f"No episode_steps.csv found for event or episode id {event_id!r} in {dataset.root}"
        ) from exc
    return EpisodeStepSeries(
        dataset_label=dataset.label,
        event_id=event_id,
        source_path=path,
        rows=tuple(_read_csv_rows(path)),
    )


def _resolve_summary_paths(root: Path) -> list[Path]:
    if root.is_file():
        if root.name not in _SUMMARY_FILENAMES:
            raise ValueError(f"Unsupported summary CSV name: {root}")
        return [root]
    aggregate = root / "aggregate" / "episode_summaries.csv"
    if aggregate.exists():
        return [aggregate]
    paths = sorted(root.rglob("episode_summary.csv"))
    paths = [path for path in paths if _is_inside_generated_run(root, path)]
    if not paths:
        raise FileNotFoundError(f"No episode summary CSV files found under {root}")
    return paths


def _discover_step_logs(root: Path, summaries: Iterable[Mapping[str, Any]]) -> dict[str, Path]:
    if root.is_file():
        search_root = root.parent
    else:
        search_root = root
    by_parent_name = {
        path.parent.name: path
        for path in sorted(search_root.rglob("episode_steps.csv"))
        if _is_inside_generated_run(search_root, path)
    }
    step_logs: dict[str, Path] = {}
    for row in summaries:
        path_value = row.get("step_log_path")
        path = Path(str(path_value)) if path_value else None
        if path is not None and path.exists():
            _register_step_log(step_logs, row, path)
            continue
        episode_id = str(row.get("episode_id") or row.get("event_id") or "")
        if episode_id and episode_id in by_parent_name:
            _register_step_log(step_logs, row, by_parent_name[episode_id])
    return step_logs


def _register_step_log(step_logs: dict[str, Path], row: Mapping[str, Any], path: Path) -> None:
    for key in ("event_id", "episode_id"):
        value = row.get(key)
        if value not in (None, ""):
            step_logs[str(value)] = path


def _read_csv_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as fp:
        return [dict(row) for row in csv.DictReader(fp)]


def _normalize_summary_row(row: Mapping[str, Any], source_path: Path) -> dict[str, Any]:
    normalized = dict(row)
    if not normalized.get("episode_reward") and normalized.get("reward"):
        normalized["episode_reward"] = normalized["reward"]
    if not normalized.get("episode_steps") and normalized.get("steps"):
        normalized["episode_steps"] = normalized["steps"]
    if not normalized.get("event_id") and normalized.get("episode_id"):
        normalized["event_id"] = normalized["episode_id"]
    normalized["_summary_path"] = str(source_path)
    return normalized


def _coerce_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _default_label(path: Path) -> str:
    if path.is_file():
        return path.parent.name or path.stem
    return path.name


def _is_inside_generated_run(root: Path, path: Path) -> bool:
    del root
    parts = set(path.parts)
    return not {"_runtime_tmp", "__pycache__", "docs", "_build"}.intersection(parts)
