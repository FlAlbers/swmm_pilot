"""Configuration helpers for the optional SWMM-Pilot web API."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


_DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class WebApiConfig:
    """Resolved configuration for the read-only web API."""

    repo_root: Path
    run_roots: tuple[Path, ...]
    mlflow_ui_url: str | None = None

    @classmethod
    def from_env(cls) -> "WebApiConfig":
        repo_root = Path(os.environ.get("SWMM_PILOT_REPO_ROOT", str(_DEFAULT_REPO_ROOT))).resolve()
        raw_run_roots = os.environ.get("SWMM_PILOT_WEB_RUN_ROOTS", "")
        if raw_run_roots.strip():
            run_roots = tuple(Path(item).resolve() for item in raw_run_roots.split(os.pathsep) if item.strip())
        else:
            run_roots = ((repo_root / "runs").resolve(),)
        mlflow_ui_url = (
            os.environ.get("SWMM_PILOT_MLFLOW_UI_URL")
            or _infer_mlflow_ui_url(repo_root)
            or None
        )
        return cls(
            repo_root=repo_root,
            run_roots=run_roots,
            mlflow_ui_url=mlflow_ui_url,
        )


def _infer_mlflow_ui_url(repo_root: Path) -> str | None:
    explicit = os.environ.get("MLFLOW_TRACKING_URI")
    if explicit and explicit.startswith(("http://", "https://")):
        return explicit
    if (repo_root / "mlruns").exists():
        return "http://127.0.0.1:5000"
    return None
