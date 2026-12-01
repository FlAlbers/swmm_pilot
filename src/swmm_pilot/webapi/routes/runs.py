"""Run routes for the unified SWMM-Pilot UI."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException

from ..config import WebApiConfig
from ..models import RunOverview, RunSummary
from ..services.run_index import list_runs
from ..services.run_reader import load_run_overview
from .shared import get_webapi_config


router = APIRouter(prefix="/api/runs", tags=["runs"])


@router.get("", response_model=list[RunSummary])
def get_runs(config: WebApiConfig = Depends(get_webapi_config)) -> list[RunSummary]:
    """Return all discovered run summaries."""
    return list_runs(config.run_roots, mlflow_ui_url=config.mlflow_ui_url)


@router.get("/{run_id}", response_model=RunOverview)
def get_run(run_id: str, config: WebApiConfig = Depends(get_webapi_config)) -> RunOverview:
    """Return one run detail payload by run id."""
    run_root = _resolve_run_root(run_id, config)
    if run_root is None:
        raise HTTPException(status_code=404, detail=f"Unknown run_id: {run_id}")
    return load_run_overview(run_root, mlflow_ui_url=config.mlflow_ui_url)


def _resolve_run_root(run_id: str, config: WebApiConfig) -> Path | None:
    for run in list_runs(config.run_roots, mlflow_ui_url=config.mlflow_ui_url):
        if run.run_id == run_id:
            return Path(run.run_root).resolve()
    return None
