"""Unit tests for the multi-agent SWMM Gym wrapper contract."""

from __future__ import annotations

import numpy as np
import pytest
from gymnasium import spaces

from swmm_pilot.env.swmm_gym import ControlSpec
from swmm_pilot.env.swmm_multi_agent_gym import AgentSpec, SwmmMultiAgentGym
from swmm_pilot.training.rllib_algo_ppo import preview_decoded_action


def _agent_spec(agent_id: str, target_name: str, asset_type: str = "orifice", reward_fn=None) -> AgentSpec:
    return AgentSpec(
        agent_id=agent_id,
        observation_spec=[
            "node.ST_ORIFICE.depth",
            f"link.{target_name}.setting",
            "system.rainfall",
        ],
        control_specs=(
            ControlSpec(
                asset_type=asset_type,
                target_name=target_name,
                control_field="setting",
                action_mode="discrete",
                discrete_values=(0.0, 0.5, 1.0),
            ),
        ),
        agent_reward_fn=reward_fn,
    )


def test_swmm_multi_agent_gym_builds_dict_spaces(swmm_test_inp) -> None:
    env = SwmmMultiAgentGym(
        inp_path=str(swmm_test_inp),
        agent_specs=[
            _agent_spec("agent_v1", "OR_SETTING"),
            _agent_spec("agent_v2", "W_SETTING", asset_type="weir"),
        ],
    )
    try:
        assert isinstance(env.action_space, spaces.Dict)
        assert isinstance(env.observation_space, spaces.Dict)
        assert env.possible_agents == ["agent_v1", "agent_v2"]
        assert env.agents == []
        assert set(env.action_space.spaces) == {"agent_v1", "agent_v2"}
        assert all(
            isinstance(space, spaces.MultiDiscrete)
            for space in env.action_space.spaces.values()
        )
        assert env.observation_space["agent_v1"].shape == (3,)
        assert env.get_action_space("agent_v1") == env.action_spaces["agent_v1"]
        assert env.get_observation_space("agent_v2") == env.observation_spaces["agent_v2"]
    finally:
        env.close()


def test_swmm_multi_agent_gym_step_returns_agent_dicts(
    swmm_test_inp,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def shared_reward(payload):
        captured["shared_payload"] = payload
        return 2.0, {"shared_extra": 1}

    def agent_reward(payload):
        captured[payload["agent_id"]] = payload
        return 0.5, {"agent_extra": payload["agent_id"]}

    env = SwmmMultiAgentGym(
        inp_path=str(swmm_test_inp),
        agent_specs=[
            _agent_spec("agent_v1", "OR_SETTING", reward_fn=agent_reward),
            _agent_spec("agent_v2", "W_SETTING", asset_type="weir"),
        ],
        shared_reward_fn=shared_reward,
    )

    class FakeLink:
        target_setting = 0.0

    class FakeSimulation:
        def close(self) -> None:
            pass

    try:
        env._sim = FakeSimulation()
        env._nodes = {"ST_ORIFICE": object()}
        env._links = {"OR_SETTING": FakeLink(), "W_SETTING": FakeLink()}
        monkeypatch.setattr(env, "_advance_simulation_step", lambda: (False, False))
        monkeypatch.setattr(env, "_update_post_step_state", lambda: None)
        monkeypatch.setattr(
            env,
            "_get_multi_agent_obs",
            lambda: {
                "agent_v1": np.asarray([1.0, 0.5, 0.0], dtype=np.float32),
                "agent_v2": np.asarray([2.0, 1.0, 0.0], dtype=np.float32),
            },
        )

        observations, rewards, terminateds, truncateds, infos = env.step(
            {
                "agent_v1": [2],
                "agent_v2": [1],
            }
        )

        assert set(observations) == {"agent_v1", "agent_v2"}
        assert rewards == {"agent_v1": 2.5, "agent_v2": 2.0}
        assert terminateds == {"agent_v1": False, "agent_v2": False, "__all__": False}
        assert truncateds == {"agent_v1": False, "agent_v2": False, "__all__": False}
        assert infos["agent_v1"]["agent_id"] == "agent_v1"
        assert infos["agent_v1"]["shared_extra"] == 1
        assert infos["agent_v1"]["agent_extra"] == "agent_v1"
        assert env._links["OR_SETTING"].target_setting == 1.0
        assert env._links["W_SETTING"].target_setting == 0.5
        assert captured["shared_payload"]["actions_by_agent"]["agent_v1"].tolist() == [1.0]
        assert captured["agent_v1"]["observation_by_label"]["node.ST_ORIFICE.depth"] == 1.0
    finally:
        env.close()


def test_swmm_multi_agent_gym_logs_team_reward_without_shared_reward_multiplier(
    swmm_test_inp,
) -> None:
    env = SwmmMultiAgentGym(
        inp_path=str(swmm_test_inp),
        agent_specs=[
            _agent_spec("agent_v1", "OR_SETTING"),
            _agent_spec("agent_v2", "W_SETTING", asset_type="weir"),
        ],
    )
    try:
        assert env._episode_log_reward(
            {"agent_v1": 2.0, "agent_v2": 2.0},
            {
                "agent_v1": {"shared_reward": 2.0, "agent_reward": 0.0},
                "agent_v2": {"shared_reward": 2.0, "agent_reward": 0.0},
            },
        ) == 2.0
        assert env._episode_log_reward(
            {"agent_v1": 2.5, "agent_v2": 3.0},
            {
                "agent_v1": {"shared_reward": 2.0, "agent_reward": 0.5},
                "agent_v2": {"shared_reward": 2.0, "agent_reward": 1.0},
            },
        ) == 3.5
    finally:
        env.close()


def test_swmm_multi_agent_gym_requires_all_agent_actions(swmm_test_inp) -> None:
    env = SwmmMultiAgentGym(
        inp_path=str(swmm_test_inp),
        agent_specs=[
            _agent_spec("agent_v1", "OR_SETTING"),
            _agent_spec("agent_v2", "W_SETTING", asset_type="weir"),
        ],
    )
    try:
        with pytest.raises(ValueError, match="Missing actions"):
            env._decode_multi_agent_action({"agent_v1": [0]})
        with pytest.raises(ValueError, match="Unknown agents"):
            env._decode_multi_agent_action(
                {
                    "agent_v1": [0],
                    "agent_v2": [0],
                    "agent_v3": [0],
                }
            )
    finally:
        env.close()


def test_rllib_preview_decodes_multi_agent_actions(swmm_test_inp) -> None:
    preview = preview_decoded_action(
        {
            "inp_path": str(swmm_test_inp),
            "agent_specs": [
                _agent_spec("agent_v1", "OR_SETTING"),
                _agent_spec("agent_v2", "W_SETTING", asset_type="weir"),
            ],
        },
        env_name="swmm_multi_agent_gym",
    )

    assert set(preview["decoded_action"]) == {"agent_v1", "agent_v2"}
    assert "orifice:OR_SETTING:setting" in preview["decoded_action"]["agent_v1"]
    assert "weir:W_SETTING:setting" in preview["decoded_action"]["agent_v2"]
