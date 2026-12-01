"""Viewer discovery routes for the unified SWMM-Pilot UI."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query

from ..config import WebApiConfig
from ..models import PickedPathResponse, ViewerArtifactDetail, ViewerArtifactSummary, ViewerWebPayload
from ..services.run_index import list_runs
from ..services.viewer_payload import load_custom_viewer_web_payload, load_viewer_web_payload
from ..services.viewer_reader import list_viewer_artifacts, load_viewer_artifact_detail
from .shared import get_webapi_config


router = APIRouter(prefix="/api/runs/{run_id}/viewer", tags=["viewer"])
custom_router = APIRouter(prefix="/api/viewer", tags=["viewer"])

try:
    from tkinter import Tk, filedialog
except ImportError:
    Tk = None
    filedialog = None


@router.get("", response_model=list[ViewerArtifactSummary])
def get_viewer_artifacts(run_id: str, config: WebApiConfig = Depends(get_webapi_config)) -> list[ViewerArtifactSummary]:
    """Return viewer-launchable artifact groups for one run."""
    run_root = _resolve_run_root(run_id, config)
    if run_root is None:
        raise HTTPException(status_code=404, detail=f"Unknown run_id: {run_id}")
    return list_viewer_artifacts(run_root)


@router.get("/detail", response_model=ViewerArtifactDetail)
def get_viewer_artifact_detail(
    run_id: str,
    artifact_id: str = Query(...),
    config: WebApiConfig = Depends(get_webapi_config),
) -> ViewerArtifactDetail:
    """Return CSV-backed detail for one discovered viewer artifact."""
    run_root = _resolve_run_root(run_id, config)
    if run_root is None:
        raise HTTPException(status_code=404, detail=f"Unknown run_id: {run_id}")
    try:
        return load_viewer_artifact_detail(run_root, artifact_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/payload", response_model=ViewerWebPayload)
def get_viewer_payload(
    run_id: str,
    artifact_id: str = Query(...),
    mode: str = "hydraulics",
    pollutant: str | None = None,
    node_id: list[str] = Query(default_factory=list),
    link_id: list[str] = Query(default_factory=list),
    node_selection: str | None = Query(default=None),
    link_selection: str | None = Query(default=None),
    config: WebApiConfig = Depends(get_webapi_config),
) -> ViewerWebPayload:
    """Return a web-native viewer payload built from the actual desktop viewer data stack."""
    run_root = _resolve_run_root(run_id, config)
    if run_root is None:
        raise HTTPException(status_code=404, detail=f"Unknown run_id: {run_id}")
    try:
        return load_viewer_web_payload(
            run_root,
            artifact_id,
            mode=mode,
            pollutant=pollutant,
            selected_node_ids=[] if node_selection == "empty" and not node_id else (node_id if node_id else None),
            selected_link_ids=[] if link_selection == "empty" and not link_id else (link_id if link_id else None),
        )
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@custom_router.get("/custom/payload", response_model=ViewerWebPayload)
def get_custom_viewer_payload(
    inp_path: str = Query(...),
    out_path: str = Query(...),
    csv_path: str | None = None,
    mode: str = "hydraulics",
    pollutant: str | None = None,
    node_id: list[str] = Query(default_factory=list),
    link_id: list[str] = Query(default_factory=list),
    node_selection: str | None = Query(default=None),
    link_selection: str | None = Query(default=None),
) -> ViewerWebPayload:
    """Return a viewer payload directly from explicit local paths."""
    try:
        return load_custom_viewer_web_payload(
            inp_path=inp_path,
            out_path=out_path,
            csv_path=csv_path,
            mode=mode,
            pollutant=pollutant,
            selected_node_ids=[] if node_selection == "empty" and not node_id else (node_id if node_id else None),
            selected_link_ids=[] if link_selection == "empty" and not link_id else (link_id if link_id else None),
        )
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@custom_router.get("/pick-file", response_model=PickedPathResponse)
def pick_viewer_file(kind: str = Query(..., pattern="^(inp|out|csv)$")) -> PickedPathResponse:
    """Open a local file dialog for viewer source selection."""
    if Tk is None or filedialog is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Local file picker is unavailable because tkinter is not installed in this Python environment. "
                "Provide paths directly or install the optional tkinter system package."
            ),
        )
    filetypes = {
        "inp": [("SWMM input", "*.inp"), ("All files", "*.*")],
        "out": [("SWMM output", "*.out"), ("All files", "*.*")],
        "csv": [("CSV files", "*.csv"), ("All files", "*.*")],
    }
    try:
        root = Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        try:
            selected_path = filedialog.askopenfilename(
                title=f"Select {kind.upper()} file",
                filetypes=filetypes[kind],
            )
        finally:
            root.destroy()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to open file dialog: {exc}") from exc
    return PickedPathResponse(path=selected_path or None)


def _resolve_run_root(run_id: str, config: WebApiConfig) -> Path | None:
    for run in list_runs(config.run_roots, mlflow_ui_url=config.mlflow_ui_url):
        if run.run_id == run_id:
            return Path(run.run_root).resolve()
    return None
