"""End-to-end smoke test for Astlingen multi-agent SWMM control.

This script proves the live path:

Astlingen scenario -> SwmmMultiAgentGym -> PySWMM reset/step -> multi-agent
observation/reward/done/info dictionaries.

It intentionally does not train a policy. The goal is to validate the
environment contract before adding RLlib multi-agent policy configuration.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (REPO_ROOT, REPO_ROOT / "src"):
    _path_str = str(_path)
    if _path_str not in sys.path:
        sys.path.insert(0, _path_str)

from scripts.smoke_tests._shared import print_result
from swmm_pilot.env.swmm_multi_agent_gym import SwmmMultiAgentGym
from swmm_pilot.scenario_tools import build_event_specs, build_partition_event_configs
from scripts.smoke_tests._shared import resolve_smoke_astlingen_input
from swmm_pilot.scenarios.astlingen_multi_agent import build_astlingen_multi_agent_scenario


MAX_STEPS = 6
TEST_EVENT_DATES = ("04.10.2000",)


def _deterministic_actions(env: SwmmMultiAgentGym, step_index: int) -> dict[str, list[int]]:
    """Return one valid discrete action for every Astlingen actuator agent."""
    actions: dict[str, list[int]] = {}
    for agent_offset, agent_id in enumerate(env.possible_agents):
        target = env._get_agent_spec(agent_id).control_specs[0]
        assert target.discrete_values is not None
        action_count = len(target.discrete_values)
        actions[agent_id] = [int((step_index + agent_offset) % action_count)]
    return actions


def _assert_agent_dict(name: str, value: dict, agent_ids: set[str]) -> None:
    missing = agent_ids - set(value)
    if missing:
        raise AssertionError(f"{name} missing agents: {sorted(missing)}")


def main() -> None:
    shared_root = Path(
        os.environ.get("SWMM_PILOT_SHARED_ROOT", str(REPO_ROOT))
    ).resolve()
    astlingen_input = resolve_smoke_astlingen_input(shared_root=shared_root)
    scenario = build_astlingen_multi_agent_scenario(
        shared_root=shared_root,
        train_events=tuple(
            build_event_specs(
                TEST_EVENT_DATES,
                prefix="train",
                base_input_file=astlingen_input,
                event_duration_days=2,
            )
        ),
    )
    first_event = build_partition_event_configs(scenario.train_events)[0][0]
    env_config = scenario.build_env_config()
    env_config.update(
        {
            "event_map": {first_event["event_id"]: first_event},
            "event_order": [first_event["event_id"]],
            "max_steps": MAX_STEPS,
        }
    )
    env = SwmmMultiAgentGym(**env_config)
    agent_ids = set(env.agent_ids)
    step_count = 0
    last_rewards: dict[str, float] = {}
    last_infos: dict[str, dict] = {}

    try:
        observations, infos = env.reset()
        _assert_agent_dict("reset observations", observations, agent_ids)
        _assert_agent_dict("reset infos", infos, agent_ids)
        if env.agents != env.possible_agents:
            raise AssertionError(
                f"Active agents {env.agents!r} did not match possible agents {env.possible_agents!r}"
            )
        for agent_id, observation in observations.items():
            observation_array = np.asarray(observation, dtype=np.float32)
            if observation_array.shape != env.observation_spaces[agent_id].shape:
                raise AssertionError(
                    f"{agent_id} observation shape {observation_array.shape} "
                    f"!= {env.observation_spaces[agent_id].shape}"
                )
            if not np.isfinite(observation_array).all():
                raise AssertionError(f"{agent_id} reset observation is not finite")

        print(
            "swmm_multi_agent_astlingen_reset",
            {
                "event_id": first_event["event_id"],
                "agent_ids": list(env.possible_agents),
                "observation_shapes": {
                    agent_id: tuple(np.asarray(obs).shape)
                    for agent_id, obs in observations.items()
                },
                "action_spaces": {
                    agent_id: str(env.action_spaces[agent_id])
                    for agent_id in sorted(agent_ids)
                },
            },
        )

        for step_index in range(MAX_STEPS):
            actions = _deterministic_actions(env, step_index)
            observations, rewards, terminateds, truncateds, infos = env.step(actions)
            step_count += 1
            _assert_agent_dict("step observations", observations, agent_ids)
            _assert_agent_dict("step rewards", rewards, agent_ids)
            _assert_agent_dict("step infos", infos, agent_ids)
            if "__all__" not in terminateds or "__all__" not in truncateds:
                raise AssertionError("terminateds/truncateds must include '__all__'")
            for agent_id, reward in rewards.items():
                if not np.isfinite(float(reward)):
                    raise AssertionError(f"{agent_id} reward is not finite: {reward}")
                if infos[agent_id].get("agent_id") != agent_id:
                    raise AssertionError(f"{agent_id} info did not preserve agent_id")
            last_rewards = {agent_id: float(value) for agent_id, value in rewards.items()}
            last_infos = {agent_id: dict(info) for agent_id, info in infos.items()}
            if terminateds["__all__"] or truncateds["__all__"]:
                break

        print(
            "swmm_multi_agent_astlingen_step_summary",
            {
                "steps": step_count,
                "last_rewards": last_rewards,
                "last_swmm_time": {
                    agent_id: str(info.get("swmm_time"))
                    for agent_id, info in last_infos.items()
                },
                "last_event_ids": {
                    agent_id: info.get("event_id")
                    for agent_id, info in last_infos.items()
                },
            },
        )
    finally:
        env.close()

    print_result(
        "swmm_multi_agent_astlingen",
        agents=len(agent_ids),
        steps=step_count,
        event_id=first_event["event_id"],
        base_input=scenario.base_input_file,
    )


if __name__ == "__main__":
    main()
