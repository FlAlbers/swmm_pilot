"""Top-level package for swmm_pilot."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any


__all__ = ["control", "reward", "signal"]

if TYPE_CHECKING:
    from .control_builder import control as control
    from .reward_builder import reward as reward
    from .signal_builder import signal as signal


def __getattr__(name: str) -> Any:
    if name == "control":
        return import_module("swmm_pilot.control_builder").control
    if name == "reward":
        return import_module("swmm_pilot.reward_builder").reward
    if name == "signal":
        return import_module("swmm_pilot.signal_builder").signal
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
