"""Astlingen multi-agent scenario builders."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from swmm_pilot import signal
from swmm_pilot.env.swmm_multi_agent_gym import AgentSpec
from swmm_pilot.orchestration import EventSpec
from swmm_pilot.legacy_rewards import CsoDeltaReward
from swmm_pilot.scenario_tools.scenario import Scenario

from .astlingen import (
    ASTLINGEN_CSO_NODE_IDS,
    ASTLINGEN_CSO_NODE_WEIGHTS,
    ASTLINGEN_CONTROL_SPECS,
    ASTLINGEN_DEFAULT_REWARD_SCALE,
    ensure_astlingen_input_file,
    resolve_astlingen_runtime_input,
    _validate_astlingen_input,
)


ASTLINGEN_AGENT_NODE_IDS_BY_TARGET = {
    "V2": ("T2", "J13", "J17"),
    "V3": ("T3", "J12", "J14"),
    "V4": ("T4", "J5", "J6"),
    "V6": ("T6", "J8", "J9"),
}


def build_astlingen_agent_observation_spec(target_name: str) -> list[str]:
    """Return local signal refs for one Astlingen actuator agent."""
    node_ids = ASTLINGEN_AGENT_NODE_IDS_BY_TARGET.get(target_name, ())
    return [
        *(signal.node(node_id).depth for node_id in node_ids),
        signal.link(target_name).current_setting,
        signal.system().rainfall,
        signal.system().rainfall_past(15),
        signal.system().rainfall_past(30),
        signal.system().rainfall_past(60),
    ]


def build_astlingen_multi_agent_scenario(
    *,
    shared_root: Path,
    train_events: Sequence[EventSpec],
    eval_events: Sequence[EventSpec] = (),
    base_input_file: Path | None = None,
    control_interval_sec: int = 300,
    control_specs: Sequence[Any] = ASTLINGEN_CONTROL_SPECS,
    reward_scale: float = ASTLINGEN_DEFAULT_REWARD_SCALE,
    strip_model_controls: bool = True,
    metadata: Mapping[str, Any] | None = None,
) -> Scenario:
    """Build public multi-agent Astlingen scenario from explicit train/eval event lists."""
    shared_root = Path(shared_root).resolve()
    source_input = (
        Path(base_input_file).resolve()
        if base_input_file is not None
        else ensure_astlingen_input_file(shared_root=shared_root)
    )
    resolved_input = resolve_astlingen_runtime_input(
        shared_root=shared_root,
        base_input_file=source_input,
        strip_model_controls=strip_model_controls,
    )
    _validate_astlingen_input(shared_root=shared_root, base_input_file=resolved_input)
    resolved_control_specs = tuple(control_specs)
    agent_specs = tuple(
        AgentSpec(
            agent_id=f"agent_{target.target_name.lower()}",
            observation_spec=build_astlingen_agent_observation_spec(target.target_name),
            control_specs=(target,),
        )
        for target in resolved_control_specs
    )
    shared_reward_fn = CsoDeltaReward(
        tuple(ASTLINGEN_CSO_NODE_WEIGHTS.keys()),
        scale=reward_scale,
    )
    scenario_metadata = {
        "shared_root": str(shared_root),
        "base_input_file": str(resolved_input),
        "source_input_file": str(source_input),
        "agent_ids": tuple(spec.agent_id for spec in agent_specs),
        "action_settings": {
            target.target_name: tuple(target.discrete_values or ())
            for target in resolved_control_specs
        },
        "action_settings_note": "Each listed actuator can use three distinct discrete actions.",
        "control_interval_sec": int(control_interval_sec),
        "reward_scale": float(reward_scale),
        "strip_model_controls": bool(strip_model_controls),
        "cso_node_ids": tuple(ASTLINGEN_CSO_NODE_WEIGHTS.keys()),
        "reward_mode": "shared team reward copied to every agent",
        "train_event_ids": tuple(event.event_id for event in train_events),
        "eval_event_ids": tuple(event.event_id for event in eval_events),
    }
    if metadata:
        scenario_metadata.update(dict(metadata))
    return Scenario(
        inp_path=resolved_input,
        train_events=tuple(train_events),
        eval_events=tuple(eval_events),
        control_interval_sec=int(control_interval_sec),
        metadata=scenario_metadata,
        env_options={
            "agent_specs": agent_specs,
            "cso_node_ids": ASTLINGEN_CSO_NODE_IDS,
            "shared_reward_fn": shared_reward_fn,
        },
    )


__all__ = [
    "ASTLINGEN_AGENT_NODE_IDS_BY_TARGET",
    "build_astlingen_agent_observation_spec",
    "build_astlingen_multi_agent_scenario",
]
