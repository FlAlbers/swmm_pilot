"""User-facing scenario/task definitions."""

from __future__ import annotations

from importlib import import_module
from typing import Any


__all__ = [
    "ASTLINGEN_CONTROL_SPECS",
    "ASTLINGEN_DEFAULT_REWARD_SCALE",
    "BELLINGE_CONTROL_SPECS",
    "BELLINGE_DEFAULT_REWARD_SCALE",
    "build_astlingen_episode_summary_signal_refs",
    "build_astlingen_multi_agent_scenario",
    "build_astlingen_observation_spec",
    "build_astlingen_rain_gage_observation_spec",
    "build_astlingen_scenario",
    "build_astlingen_step_info_signal_refs",
    "build_bellinge_episode_summary_signal_refs",
    "build_bellinge_floodpen_reward",
    "build_bellinge_observation_spec",
    "build_bellinge_scenario",
    "build_bellinge_step_info_signal_refs",
]


def __getattr__(name: str) -> Any:
    if name == "build_astlingen_multi_agent_scenario":
        return import_module("swmm_pilot.scenarios.astlingen_multi_agent").build_astlingen_multi_agent_scenario

    astlingen = import_module("swmm_pilot.scenarios.astlingen")
    if hasattr(astlingen, name):
        return getattr(astlingen, name)
    bellinge = import_module("swmm_pilot.scenarios.bellinge")
    if hasattr(bellinge, name):
        return getattr(bellinge, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
