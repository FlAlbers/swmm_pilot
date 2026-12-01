"""Run-level readers for the web API."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from swmm_pilot.reporting.report_loaders import load_run_manifest, load_run_summary_data

from ..models import RunOverview
from .mlflow_bridge import build_mlflow_link
from .run_index import _resolve_started_at


def load_run_overview(run_root: Path, *, mlflow_ui_url: str | None = None) -> RunOverview:
    """Load one expanded run payload from the local artifact layout."""
    manifest = load_run_manifest(run_root)
    summary = load_run_summary_data(run_root, manifest)
    metadata = dict(manifest.get("metadata") or {})
    return RunOverview(
        run_id=str(summary.run_id or run_root.name),
        experiment_id=str(summary.experiment_id or "unknown"),
        run_root=str(run_root.resolve()),
        algorithm=summary.algorithm,
        framework=summary.framework,
        started_at=_resolve_started_at(str(summary.run_id or run_root.name)),
        control_interval_sec=summary.control_interval_sec,
        reward_mode=summary.reward_mode,
        reward_scale=summary.reward_scale,
        reward_fn=summary.reward_fn,
        control_targets=[str(item) for item in summary.control_specs],
        action_settings=dict(summary.action_settings),
        model_hidden_layers=[int(item) for item in (summary.model_hidden_layers or ())],
        model_activation=summary.model_activation,
        model_details=dict(summary.model_details),
        training_iterations_target=summary.training_iterations_target,
        training_iteration_last=summary.training_iteration_last,
        training_details={str(key): value for key, value in summary.training_details.items()},
        report_available=(run_root / "report" / "report.md").exists(),
        viewer_available=any(_iter_viewer_episode_bases(run_root)),
        mlflow=build_mlflow_link(
            tracking_uri=metadata.get("tracking_uri"),
            configured_ui_url=mlflow_ui_url,
            metadata=metadata,
        ),
    )


def _iter_viewer_episode_bases(run_root: Path):
    for phase in ("train", "eval"):
        artifact_root = run_root / "artifacts" / phase
        if not artifact_root.exists():
            continue
        for out_path in sorted(artifact_root.rglob("*.out")):
            base_path = out_path.with_suffix("")
            if base_path.with_suffix(".inp").exists():
                yield base_path
