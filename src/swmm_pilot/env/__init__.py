"""Environment package and optional Gymnasium registration for swmm_pilot."""

from __future__ import annotations

from importlib import import_module
from typing import Any


def _register_gym_envs() -> None:
    try:
        from gymnasium.envs.registration import register
    except ModuleNotFoundError:
        return

    register(
        id="SwmmGym-v0",
        entry_point="swmm_pilot.env:SwmmGym",
    )
    register(
        id="SwmmMultiAgentGym-v0",
        entry_point="swmm_pilot.env:SwmmMultiAgentGym",
    )


_register_gym_envs()

__all__ = ["SwmmGym", "SwmmMultiAgentGym"]


def __getattr__(name: str) -> Any:
    if name == "SwmmGym":
        return import_module("swmm_pilot.env.swmm_gym").SwmmGym
    if name == "SwmmMultiAgentGym":
        return import_module("swmm_pilot.env.swmm_multi_agent_gym").SwmmMultiAgentGym
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
