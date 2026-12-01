"""Experiment routes for the unified SWMM-Pilot UI."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from ..config import WebApiConfig
from ..models import ExperimentDetail, ExperimentSummary
from ..services.run_index import get_experiment_detail, list_experiments
from .shared import get_webapi_config


router = APIRouter(prefix="/api/experiments", tags=["experiments"])


@router.get("", response_model=list[ExperimentSummary])
def get_experiments(config: WebApiConfig = Depends(get_webapi_config)) -> list[ExperimentSummary]:
    """Return discovered experiment summaries."""
    return list_experiments(config.run_roots, mlflow_ui_url=config.mlflow_ui_url)


@router.get("/{experiment_id}", response_model=ExperimentDetail)
def get_experiment(experiment_id: str, config: WebApiConfig = Depends(get_webapi_config)) -> ExperimentDetail:
    """Return one expanded experiment payload."""
    try:
        return get_experiment_detail(
            experiment_id,
            config.run_roots,
            mlflow_ui_url=config.mlflow_ui_url,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
