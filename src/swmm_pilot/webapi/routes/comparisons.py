"""Comparison routes for event- and report-level run inspection."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query

from ..config import WebApiConfig
from ..models import EventArtifactSummary, EventSeriesResponse, RunComparisonRequest, RunComparisonResponse, RunOverview
from ..services.comparison_service import build_event_series_comparison, build_run_comparison, list_event_artifacts
from ..services.run_index import list_runs
from ..services.run_reader import load_run_overview
from .shared import get_webapi_config


router = APIRouter(tags=["comparisons"])


@router.get("/api/runs/{run_id}/events", response_model=list[EventArtifactSummary])
def get_event_artifacts(run_id: str, config: WebApiConfig = Depends(get_webapi_config)) -> list[EventArtifactSummary]:
    """Return event artifact summaries for one run."""
    run_root = _resolve_run_root(run_id, config)
    if run_root is None:
        raise HTTPException(status_code=404, detail=f"Unknown run_id: {run_id}")
    return list_event_artifacts(run_root)


@router.post("/api/comparisons/runs", response_model=RunComparisonResponse)
def compare_runs(
    request: RunComparisonRequest,
    config: WebApiConfig = Depends(get_webapi_config),
) -> RunComparisonResponse:
    """Return a multi-run comparison payload."""
    resolved_runs: list[tuple[RunOverview, Path]] = []
    missing_run_ids: list[str] = []

    for run_id in request.run_ids:
        run_root = _resolve_run_root(run_id, config)
        if run_root is None:
            missing_run_ids.append(run_id)
            continue
        resolved_runs.append((load_run_overview(run_root, mlflow_ui_url=config.mlflow_ui_url), run_root))

    if missing_run_ids:
        missing_text = ", ".join(sorted(missing_run_ids))
        raise HTTPException(status_code=404, detail=f"Unknown run_id(s): {missing_text}")
    return build_run_comparison(resolved_runs)


@router.get("/api/comparisons/events/{event_id}", response_model=EventSeriesResponse)
def compare_event_series(
    event_id: str,
    run_id: list[str] = Query(default_factory=list),
    metric: str = "total_flood_vol",
    config: WebApiConfig = Depends(get_webapi_config),
) -> EventSeriesResponse:
    """Return dynamic event-series data across selected runs."""
    if not run_id:
        raise HTTPException(status_code=400, detail="At least one run_id query parameter is required.")
    resolved_runs: list[tuple[RunOverview, Path]] = []
    missing_run_ids: list[str] = []
    for item in run_id:
        run_root = _resolve_run_root(item, config)
        if run_root is None:
            missing_run_ids.append(item)
            continue
        resolved_runs.append((load_run_overview(run_root, mlflow_ui_url=config.mlflow_ui_url), run_root))
    if missing_run_ids:
        missing_text = ", ".join(sorted(missing_run_ids))
        raise HTTPException(status_code=404, detail=f"Unknown run_id(s): {missing_text}")
    try:
        return build_event_series_comparison(resolved_runs, event_id=event_id, metric=metric)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


def _resolve_run_root(run_id: str, config: WebApiConfig) -> Path | None:
    for run in list_runs(config.run_roots, mlflow_ui_url=config.mlflow_ui_url):
        if run.run_id == run_id:
            return Path(run.run_root).resolve()
    return None
