"""MLflow link routes for the unified SWMM Pilot UI."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException

from ..config import WebApiConfig
from ..models import MlflowLink
from ..services.run_index import list_runs
from ..services.run_reader import load_run_overview
from .shared import get_webapi_config


router = APIRouter(prefix="/api/runs/{run_id}/mlflow-link", tags=["mlflow"])


@router.get("", response_model=MlflowLink)
def get_mlflow_link(run_id: str, config: WebApiConfig = Depends(get_webapi_config)) -> MlflowLink:
    """Return resolved MLflow link data for one run."""
    run_root = _resolve_run_root(run_id, config)
    if run_root is None:
        raise HTTPException(status_code=404, detail=f"Unknown run_id: {run_id}")
    overview = load_run_overview(run_root, mlflow_ui_url=config.mlflow_ui_url)
    return overview.mlflow


def _resolve_run_root(run_id: str, config: WebApiConfig) -> Path | None:
    for run in list_runs(config.run_roots, mlflow_ui_url=config.mlflow_ui_url):
        if run.run_id == run_id:
            return Path(run.run_root).resolve()
    return None
