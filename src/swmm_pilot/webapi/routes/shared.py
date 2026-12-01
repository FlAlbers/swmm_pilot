"""Shared dependency helpers for the web API routes."""

from __future__ import annotations

from functools import lru_cache

from ..config import WebApiConfig


@lru_cache(maxsize=1)
def get_webapi_config() -> WebApiConfig:
    """Return cached web API config for the process."""
    return WebApiConfig.from_env()
