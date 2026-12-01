"""Event artifact discovery and comparison helpers for run comparison pages."""

from __future__ import annotations

from pathlib import Path
import re

from swmm_pilot.reporting.report_loaders import load_event_series_artifact

from ..models import EventArtifactSummary, EventSeriesResponse, RunComparisonEntry, RunComparisonResponse, RunOverview, SeriesPoint
from .viewer_reader import list_viewer_artifacts


EVENT_TIMESTAMP_PATTERN = re.compile(r"(\d{8}_\d{4})")


def list_event_artifacts(run_root: Path) -> list[EventArtifactSummary]:
    """List train/eval event CSV artifacts for one run."""
    items: list[EventArtifactSummary] = []
    for phase in ("train", "eval"):
        artifact_root = run_root / "artifacts" / phase
        if not artifact_root.exists():
            continue
        for csv_path in sorted(artifact_root.rglob("*.csv")):
            items.append(
                EventArtifactSummary(
                    event_id=csv_path.stem,
                    csv_path=str(csv_path.resolve()),
                    phase=phase,
                )
            )
    return items


def build_run_comparison(entries: list[tuple[RunOverview, Path]]) -> RunComparisonResponse:
    """Build a comparison payload for a set of resolved runs."""
    compared_runs: list[RunComparisonEntry] = []
    event_id_sets: list[set[str]] = []

    for run, run_root in entries:
        events = list_event_artifacts(run_root)
        viewer_artifacts = list_viewer_artifacts(run_root)
        event_id_sets.append(_comparable_event_ids(events))
        compared_runs.append(
            RunComparisonEntry(
                run=run,
                events=events,
                viewer_artifacts=viewer_artifacts,
            )
        )

    shared_event_ids = sorted(set.intersection(*event_id_sets)) if event_id_sets else []
    return RunComparisonResponse(
        run_ids=[run.run_id for run, _ in entries],
        shared_event_ids=shared_event_ids,
        compared_runs=compared_runs,
    )


def build_event_series_comparison(
    entries: list[tuple[RunOverview, Path]],
    *,
    event_id: str,
    metric: str = "total_flood_vol",
) -> EventSeriesResponse:
    """Build multi-run time series payload for one shared event."""
    series_by_run: dict[str, list[SeriesPoint]] = {}
    labels: list[str] = []
    final_values: dict[str, float] = {}

    for run, run_root in entries:
        artifact = load_event_series_artifact(
            run_root,
            event_id=event_id,
            label=run.run_id,
            value_column=metric,
        )
        points: list[SeriesPoint] = []
        for row in artifact.rows:
            value = float(row[metric])
            precip_raw = row.get("precip_mmph")
            precip = float(precip_raw) if precip_raw not in (None, "") else None
            points.append(
                SeriesPoint(
                    swmm_time=str(row["swmm_time"]),
                    value=value,
                    precip_mmph=precip,
                )
            )
        series_by_run[run.run_id] = points
        labels.append(run.run_id)
        final_values[run.run_id] = float(artifact.final_value)

    return EventSeriesResponse(
        event_id=event_id,
        metric=metric,
        runs=[run.run_id for run, _ in entries],
        labels=labels,
        final_values=final_values,
        series_by_run=series_by_run,
    )


def _comparable_event_ids(events: list[EventArtifactSummary]) -> set[str]:
    comparable: set[str] = set()
    for event in events:
        if event.phase != "eval":
            continue
        comparable.add(_normalize_event_id(event.event_id))
    return comparable


def _normalize_event_id(event_id: str) -> str:
    normalized = str(event_id).strip().lower()
    timestamp_match = EVENT_TIMESTAMP_PATTERN.search(normalized)
    if timestamp_match is not None:
        return timestamp_match.group(1)
    return normalized
