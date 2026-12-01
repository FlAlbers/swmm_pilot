"""Run and experiment indexing helpers for the web API."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from pathlib import Path
import re

from swmm_pilot.reporting.report_loaders import load_run_manifest, load_run_summary_data

from ..models import ExperimentDetail, ExperimentSummary, MlflowLink, RunSummary
from .mlflow_bridge import build_mlflow_link


RUN_TIMESTAMP_PATTERN = re.compile(r"(\d{8}_\d{6})")


def list_run_roots(run_roots: tuple[Path, ...]) -> list[Path]:
    """Return all run roots that contain a structured run manifest."""
    discovered: list[Path] = []
    for root in run_roots:
        if not root.exists():
            continue
        for manifest_path in root.rglob("run_manifest.json"):
            discovered.append(manifest_path.parent.resolve())
    return sorted(set(discovered))


def list_runs(run_roots: tuple[Path, ...], *, mlflow_ui_url: str | None = None) -> list[RunSummary]:
    """Return lightweight run summaries for all discovered run roots."""
    summaries: list[RunSummary] = []
    for run_root in list_run_roots(run_roots):
        summaries.append(_build_run_summary(run_root, mlflow_ui_url=mlflow_ui_url))
    summaries.sort(key=lambda item: (item.experiment_id, item.run_id))
    return summaries


def list_experiments(run_roots: tuple[Path, ...], *, mlflow_ui_url: str | None = None) -> list[ExperimentSummary]:
    """Group discovered runs into experiment summaries."""
    runs = list_runs(run_roots, mlflow_ui_url=mlflow_ui_url)
    grouped: dict[str, list[RunSummary]] = defaultdict(list)
    for run in runs:
        grouped[run.experiment_id].append(run)
    experiments: list[ExperimentSummary] = []
    for experiment_id, items in sorted(grouped.items()):
        latest = items[-1] if items else None
        experiments.append(
            ExperimentSummary(
                experiment_id=experiment_id,
                run_count=len(items),
                algorithms=sorted({item.algorithm or "unknown" for item in items}),
                latest_run_id=(latest.run_id if latest is not None else None),
                latest_run_root=(latest.run_root if latest is not None else None),
                mlflow=(latest.mlflow if latest is not None else MlflowLink(url=None, available=False)),
            )
        )
    return experiments


def get_experiment_detail(
    experiment_id: str,
    run_roots: tuple[Path, ...],
    *,
    mlflow_ui_url: str | None = None,
) -> ExperimentDetail:
    """Return one experiment detail payload."""
    runs = [item for item in list_runs(run_roots, mlflow_ui_url=mlflow_ui_url) if item.experiment_id == experiment_id]
    if not runs:
        raise FileNotFoundError(f"Unknown experiment_id: {experiment_id}")
    return ExperimentDetail(
        experiment_id=experiment_id,
        run_ids=[item.run_id for item in runs],
        algorithms=sorted({item.algorithm or "unknown" for item in runs}),
        runs=runs,
        mlflow=runs[-1].mlflow,
    )


def _build_run_summary(run_root: Path, mlflow_ui_url: str | None) -> RunSummary:
    manifest = load_run_manifest(run_root)
    summary = load_run_summary_data(run_root, manifest)
    metadata = dict(manifest.get("metadata") or {})
    return RunSummary(
        run_id=str(summary.run_id or run_root.name),
        experiment_id=str(summary.experiment_id or "unknown"),
        run_root=str(run_root.resolve()),
        algorithm=summary.algorithm,
        framework=summary.framework,
        started_at=_resolve_started_at(str(summary.run_id or run_root.name)),
        report_available=(run_root / "report" / "report.md").exists(),
        viewer_available=any((run_root / "artifacts").rglob("*.out")) if (run_root / "artifacts").exists() else False,
        training_iteration_last=summary.training_iteration_last,
        reward_mode=summary.reward_mode,
        reward_scale=summary.reward_scale,
        mlflow=build_mlflow_link(
            tracking_uri=metadata.get("tracking_uri"),
            configured_ui_url=mlflow_ui_url,
            metadata=metadata,
        ),
    )


def _resolve_started_at(run_id: str) -> str | None:
    match = RUN_TIMESTAMP_PATTERN.search(run_id)
    if match is None:
        return None
    try:
        return datetime.strptime(match.group(1), "%Y%m%d_%H%M%S").isoformat()
    except ValueError:
        return None
