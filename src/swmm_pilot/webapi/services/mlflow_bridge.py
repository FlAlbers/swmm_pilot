"""Helpers for surfacing MLflow links without duplicating MLflow UI."""

from __future__ import annotations

from typing import Any, Mapping


def build_mlflow_link(
    *,
    tracking_uri: str | None,
    configured_ui_url: str | None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a conservative MLflow link payload."""
    metadata = dict(metadata or {})
    explicit_url = metadata.get("mlflow_ui_url")
    if explicit_url:
        return {"url": str(explicit_url), "available": True}
    explicit_tracking = metadata.get("tracking_uri")
    if explicit_tracking and str(explicit_tracking).startswith(("http://", "https://")):
        return {"url": str(explicit_tracking), "available": True}
    if configured_ui_url:
        return {"url": str(configured_ui_url), "available": True}
    if tracking_uri and str(tracking_uri).startswith(("http://", "https://")):
        return {"url": str(tracking_uri), "available": True}
    return {"url": None, "available": False}
