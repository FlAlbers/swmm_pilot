"""Report routes for the unified SWMM Pilot UI."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse

from ..config import WebApiConfig
from ..models import ReportResponse
from ..services.report_reader import load_report
from ..services.run_index import list_runs
from .shared import get_webapi_config


router = APIRouter(prefix="/api/runs/{run_id}/report", tags=["reports"])


@router.get("", response_model=ReportResponse)
def get_report(run_id: str, config: WebApiConfig = Depends(get_webapi_config)) -> ReportResponse:
    """Return generated markdown report for one run."""
    run_root = _resolve_run_root(run_id, config)
    if run_root is None:
        raise HTTPException(status_code=404, detail=f"Unknown run_id: {run_id}")
    return load_report(run_root, run_id=run_id)


@router.get("/assets/{asset_path:path}", include_in_schema=False)
def get_report_asset(run_id: str, asset_path: str, config: WebApiConfig = Depends(get_webapi_config)) -> FileResponse:
    """Return one report-local asset file for markdown rendering."""
    run_root = _resolve_run_root(run_id, config)
    if run_root is None:
        raise HTTPException(status_code=404, detail=f"Unknown run_id: {run_id}")
    report_root = (run_root / "report").resolve()
    asset = (report_root / asset_path).resolve()
    try:
        asset.relative_to(report_root)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Invalid asset path") from exc
    if not asset.exists() or not asset.is_file():
        raise HTTPException(status_code=404, detail=f"Unknown report asset: {asset_path}")
    return FileResponse(asset)


def _resolve_run_root(run_id: str, config: WebApiConfig) -> Path | None:
    for run in list_runs(config.run_roots, mlflow_ui_url=config.mlflow_ui_url):
        if run.run_id == run_id:
            return Path(run.run_root).resolve()
    return None
