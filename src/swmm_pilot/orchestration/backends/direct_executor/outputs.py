"""Output, aggregate, and status helpers for direct execution."""

from __future__ import annotations

import csv
import json
import socket
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from swmm_pilot._json import _write_json

from .models import (
    DirectExecutorConfig,
    DirectExecutorIdentity,
    DirectExecutorJob,
    DirectExecutorJobResult,
    DirectExecutorRunResult,
)


def _extract_numeric_metrics(run_result: DirectExecutorRunResult) -> dict[str, float | int]:
    """Load numeric aggregate metrics from one direct executor run result."""
    aggregate_metrics = json.loads(Path(run_result.aggregate_metrics_path).read_text(encoding="utf-8"))
    return {
        key: value
        for key, value in aggregate_metrics.items()
        if isinstance(value, (int, float)) and value is not None
    }


def _direct_executor_run_status(run_result: DirectExecutorRunResult) -> str:
    """Return a normalized run status for one direct executor result."""
    if any(result.status == "failed" for result in run_result.results):
        return "FAILED"
    return "FINISHED"


def _write_episode_result_summary(output_dir: Path, result: DirectExecutorJobResult) -> None:
    """Write one job-local summary JSON."""
    _write_json(output_dir / "summary.json", asdict(result))


def _write_run_files(
    run_dir: Path,
    config: DirectExecutorConfig,
    identity: DirectExecutorIdentity,
    jobs: list[DirectExecutorJob],
) -> tuple[Path, Path]:
    """Write the top-level manifest and config files for one run."""
    manifest_path = run_dir / "manifest.json"
    config_path = run_dir / "config.json"
    _write_json(
        manifest_path,
        {
            "identity": asdict(identity),
            "created_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "hostname": socket.gethostname(),
            "num_jobs": len(jobs),
        },
    )
    _write_json(
        config_path,
        {
            "direct_executor_config": asdict(config),
            "jobs": [asdict(job) for job in jobs],
        },
    )
    return manifest_path, config_path


def _write_aggregate_outputs(run_dir: Path, results: list[DirectExecutorJobResult]) -> tuple[Path, Path]:
    """Persist aggregate episode summaries and top-level metrics."""
    aggregate_dir = run_dir / "aggregate"
    aggregate_dir.mkdir(parents=True, exist_ok=True)
    csv_path = aggregate_dir / "episode_summaries.csv"
    metrics_path = aggregate_dir / "aggregate_metrics.json"
    event_metrics_path = aggregate_dir / "event_metrics.csv"

    rows = [asdict(result) for result in results]
    if rows:
        fieldnames: list[str] = []
        for row in rows:
            for key in row.keys():
                if key not in fieldnames:
                    fieldnames.append(key)
        with csv_path.open("w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    else:
        csv_path.write_text("", encoding="utf-8")

    completed_rewards = [
        result.reward
        for result in results
        if result.status == "completed" and result.reward is not None
    ]
    metrics = {
        "episodes_total": len(results),
        "episodes_completed": sum(result.status == "completed" for result in results),
        "episodes_failed": sum(result.status == "failed" for result in results),
        "episode_steps_total": sum(result.steps for result in results),
        "episode_reward_mean": float(np.mean(completed_rewards)) if completed_rewards else None,
        "episode_reward_min": float(np.min(completed_rewards)) if completed_rewards else None,
        "episode_reward_max": float(np.max(completed_rewards)) if completed_rewards else None,
    }
    _write_json(metrics_path, metrics)
    _write_event_metrics_csv(event_metrics_path, results)
    return csv_path, metrics_path


def _write_event_metrics_csv(output_path: Path, results: list[DirectExecutorJobResult]) -> None:
    """Persist one per-event metric table derived from episode env artifacts."""
    rows = [_build_event_metric_row(result) for result in results]
    rows = [row for row in rows if row is not None]
    if not rows:
        output_path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with output_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _build_event_metric_row(result: DirectExecutorJobResult) -> dict[str, object] | None:
    """Summarize one job result into a stable event-level metrics row."""
    row: dict[str, object] = {
        "episode_id": result.episode_id,
        "event_id": result.event_id,
        "status": result.status,
        "steps": result.steps,
        "reward": result.reward,
        "terminated": result.terminated,
        "truncated": result.truncated,
        "seed": result.seed,
        "output_dir": result.output_dir,
        "env_artifact_dir": result.env_artifact_dir,
        "summary_log_path": result.summary_log_path,
    }
    env_csv_path = _pick_env_metric_csv(result)
    if env_csv_path is None:
        return row
    event_rows = _read_csv_rows(env_csv_path)
    if not event_rows:
        row["env_csv_path"] = str(env_csv_path)
        return row
    totals = [_safe_float(item.get("total_flood_vol")) for item in event_rows]
    deltas = [_safe_float(item.get("delta_total_flood_vol")) for item in event_rows]
    valid_totals = [value for value in totals if value is not None]
    valid_deltas = [value for value in deltas if value is not None]
    row.update(
        {
            "env_csv_path": str(env_csv_path),
            "time_start": event_rows[0].get("swmm_time"),
            "time_end": event_rows[-1].get("swmm_time"),
            "final_total_flood_vol": valid_totals[-1] if valid_totals else None,
            "peak_total_flood_vol": max(valid_totals) if valid_totals else None,
            "delta_total_flood_sum": float(np.sum(valid_deltas)) if valid_deltas else None,
        }
    )
    _append_event_metric_summary(
        row,
        event_rows=event_rows,
        value_column="cso_flood_vol",
        delta_column="delta_cso_flood_vol",
        prefix="cso_flood",
    )
    _append_event_metric_summary(
        row,
        event_rows=event_rows,
        value_column="non_cso_flood_vol",
        delta_column="delta_non_cso_flood_vol",
        prefix="non_cso_flood",
    )
    return row


def _append_event_metric_summary(
    row: dict[str, object],
    *,
    event_rows: list[dict[str, str]],
    value_column: str,
    delta_column: str,
    prefix: str,
) -> None:
    values = [_safe_float(item.get(value_column)) for item in event_rows]
    deltas = [_safe_float(item.get(delta_column)) for item in event_rows]
    valid_values = [value for value in values if value is not None]
    valid_deltas = [value for value in deltas if value is not None]
    row[f"final_{prefix}_vol"] = valid_values[-1] if valid_values else None
    row[f"peak_{prefix}_vol"] = max(valid_values) if valid_values else None
    row[f"delta_{prefix}_sum"] = float(np.sum(valid_deltas)) if valid_deltas else None


def _pick_env_metric_csv(result: DirectExecutorJobResult) -> Path | None:
    """Return the env artifact csv for one episode result when present."""
    artifact_dir = result.env_artifact_dir
    if not artifact_dir:
        return None
    root = Path(artifact_dir)
    if not root.exists():
        return None
    candidates = []
    for path in root.glob("*.csv"):
        if path.name in {"episode_steps.csv", "episode_summary.csv"}:
            continue
        rows = _read_csv_rows(path)
        if not rows:
            continue
        keys = set(rows[0].keys())
        if {"step", "swmm_time", "total_flood_vol", "delta_total_flood_vol"}.issubset(keys):
            candidates.append(path)
    if not candidates:
        return None
    candidates.sort(key=lambda path: path.name.lower())
    return candidates[-1]


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fp:
        return [dict(row) for row in csv.DictReader(fp)]


def _safe_float(value: object) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


__all__ = [
    "_direct_executor_run_status",
    "_extract_numeric_metrics",
    "_write_aggregate_outputs",
    "_write_episode_result_summary",
    "_write_run_files",
]
