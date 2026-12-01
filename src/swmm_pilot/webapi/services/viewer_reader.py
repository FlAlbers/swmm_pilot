"""Viewer artifact discovery for the web API."""

from __future__ import annotations

import csv
from pathlib import Path

from ..models import ViewerArtifactDetail, ViewerArtifactSummary


def list_viewer_artifacts(run_root: Path) -> list[ViewerArtifactSummary]:
    """Discover viewer-launchable artifact bundles under one run."""
    items: list[ViewerArtifactSummary] = []
    for phase in ("train", "eval"):
        artifact_root = run_root / "artifacts" / phase
        if not artifact_root.exists():
            continue
        for out_path in sorted(artifact_root.rglob("*.out")):
            base_path = out_path.with_suffix("")
            inp_path = base_path.with_suffix(".inp")
            csv_path = base_path.with_suffix(".csv")
            artifact_id = str(out_path.relative_to(run_root / "artifacts").with_suffix("")).replace("\\", "/")
            items.append(
                ViewerArtifactSummary(
                    artifact_id=artifact_id,
                    phase=phase,
                    episode_base_path=str(base_path.resolve()),
                    inp_path=str(inp_path.resolve()) if inp_path.exists() else None,
                    out_path=str(out_path.resolve()),
                    csv_path=str(csv_path.resolve()) if csv_path.exists() else None,
                )
            )
    return items


def load_viewer_artifact_detail(run_root: Path, artifact_id: str, *, row_limit: int = 800) -> ViewerArtifactDetail:
    """Load CSV-backed detail for one discovered viewer artifact."""
    artifacts = {item.artifact_id: item for item in list_viewer_artifacts(run_root)}
    try:
        artifact = artifacts[artifact_id]
    except KeyError as exc:
        raise FileNotFoundError(f"Unknown viewer artifact id: {artifact_id}") from exc
    rows: list[dict[str, str]] = []
    columns: list[str] = []
    if artifact.csv_path:
        with Path(artifact.csv_path).open(newline="", encoding="utf-8") as fp:
            reader = csv.DictReader(fp)
            columns = list(reader.fieldnames or ())
            for index, row in enumerate(reader):
                if index >= row_limit:
                    break
                rows.append({str(key): str(value) for key, value in row.items()})
    return ViewerArtifactDetail(
        artifact=artifact,
        columns=columns,
        rows=rows,
    )
