from __future__ import annotations

"""Integration tests for the stable SwmmGym reset/step contract.

These tests focus on the info payload, reward callback wiring, and observation
shape guarantees that downstream training code relies on.
"""

from typing import Any

import gymnasium as gym
import numpy as np
import pytest

import swmm_pilot.env  # noqa: F401
from swmm_pilot import reward, signal
from swmm_pilot.env.env_contract import (
    INFO_CONTROL_ACTION_CHANGE_COUNT,
    INFO_FLOOD_RATE_TOTAL,
    INFO_FLOOD_VOL_DELTA,
    INFO_FLOOD_VOL_TOTAL,
    INFO_MAX_NODE_DEPTH,
    INFO_MAX_NODE_DEPTH_ID,
    INFO_PEN_ACTION_DELTA,
    INFO_PEN_ACTION_MAG,
    INFO_REWARD_TASK,
    INFO_SWMM_TIME,
)
from swmm_pilot.env.swmm_gym import ControlSpec


MODEL_OBS_NODE_IDS = ["ST_ORIFICE"]
MODEL_OBS_LINK_IDS = ["OR_SETTING"]
MODEL_ACTUATOR_IDS = ["OR_SETTING"]
MODEL_CONTROL_TARGET = ControlSpec(
    asset_type="orifice",
    target_name="OR_SETTING",
    control_field="setting",
    action_mode="continuous",
    bounds=(0.0, 1.0),
)
MODEL_OBSERVATION_SPEC = [
    "node.ST_ORIFICE.depth",
    "node.ST_ORIFICE.flood_vol_delta",
    "link.OR_SETTING.flow",
    "system.rainfall",
    "system.flood_vol_delta",
    "system.time_sin",
    "system.time_cos",
]


def _assert_info_keys(info: dict[str, Any], *, expect_reward_keys: bool) -> None:
    # Shared assertion for the stable env info payload returned by reset/step.
    required_keys = {
        INFO_SWMM_TIME,
        INFO_FLOOD_VOL_TOTAL,
        INFO_FLOOD_VOL_DELTA,
        INFO_FLOOD_RATE_TOTAL,
        INFO_MAX_NODE_DEPTH,
        INFO_MAX_NODE_DEPTH_ID,
        INFO_CONTROL_ACTION_CHANGE_COUNT,
        "system_units",
        "flow_units",
        "depth_units",
    }
    missing = sorted(key for key in required_keys if key not in info)
    assert not missing, f"Missing env info keys: {missing}"
    if expect_reward_keys:
        reward_keys = {
            INFO_REWARD_TASK,
            INFO_PEN_ACTION_MAG,
            INFO_PEN_ACTION_DELTA,
        }
        missing_reward = sorted(key for key in reward_keys if key not in info)
        assert not missing_reward, f"Missing reward info keys: {missing_reward}"


def _make_reward_probe() -> tuple[callable, dict[str, Any]]:
    # Capture the reward payload so the test can confirm what the env passes
    # into custom reward functions.
    captured: dict[str, Any] = {}

    def _reward(payload: dict[str, Any]):
        captured["payload"] = payload
        reward_task = -float(payload["total_flood_vol"])
        return reward_task, {
            INFO_REWARD_TASK: reward_task,
            INFO_PEN_ACTION_MAG: 0.0,
            INFO_PEN_ACTION_DELTA: 0.0,
        }

    return _reward, captured

@pytest.mark.integration
@pytest.mark.parametrize(
    ("control_target", "action"),
    [
        (
            ControlSpec(
                asset_type="orifice",
                target_name="OR_SETTING",
                control_field="setting",
                action_mode="continuous",
                bounds=(0.0, 1.0),
            ),
            [0.5],
        ),
        (
            ControlSpec(
                asset_type="orifice",
                target_name="OR_SETTING",
                control_field="setting",
                action_mode="binary",
                discrete_values=(0.0, 1.0),
            ),
            [1],
        ),
        (
            ControlSpec(
                asset_type="pump",
                target_name="P_SETTING",
                control_field="setting",
                action_mode="discrete",
                discrete_values=(0.0, 0.5, 1.0),
            ),
            [2],
        ),
    ],
)
def test_swmm_gym_info_and_reward_contract(
    swmm_test_inp,
    control_target: ControlSpec,
    action,
) -> None:
    # Run the same contract check across all supported action-mode families.
    reward_fn, captured = _make_reward_probe()
    env = gym.make(
        "SwmmGym-v0",
        inp_path=str(swmm_test_inp),
        observation_spec=MODEL_OBSERVATION_SPEC,
        control_specs=[control_target],
        control_interval_sec=300,
        reward_fn=reward_fn,
    )

    try:
        # Reset should expose the base info contract and the expected flat
        # observation shape derived from MODEL_OBSERVATION_SPEC.
        obs, info = env.reset()
        observation_labels = info["observation_labels"]
        _assert_info_keys(info, expect_reward_keys=False)
        assert obs.shape == (7,)

        # A single step is enough to verify reward callback wiring and the
        # reward-related keys merged back into the step info payload.
        obs, reward, terminated, truncated, info = env.step(action)
        _assert_info_keys(info, expect_reward_keys=True)
        assert isinstance(reward, float)
        assert "payload" in captured

        payload = captured["payload"]
        assert payload["obs_nodes"] == MODEL_OBS_NODE_IDS
        assert payload["obs_links"] == MODEL_OBS_LINK_IDS
        assert payload["actuators"] == [control_target.target_name]
        assert payload["control_specs"][0]["target_name"] == control_target.target_name
        assert payload["observation_labels"] == observation_labels
        np.testing.assert_allclose(payload["observation"], obs)
        assert payload["observation_by_label"]["system.rainfall"] == pytest.approx(
            float(obs[observation_labels.index("system.rainfall")])
        )
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
    finally:
        env.close()


@pytest.mark.integration
def test_swmm_gym_signal_refs_flow_into_reward_info_and_summary(swmm_test_inp) -> None:
    # Selected PySWMM-style signal refs should be available consistently
    # across reward payloads, step info, and the final episode summary.
    captured: dict[str, Any] = {}

    def reward_fn(payload: dict[str, Any]):
        captured["payload"] = payload
        link_flow = float(payload["signals"]["link.OR_SETTING.flow"])
        return -link_flow, {
            INFO_REWARD_TASK: -link_flow,
            INFO_PEN_ACTION_MAG: 0.0,
            INFO_PEN_ACTION_DELTA: 0.0,
        }

    env = gym.make(
        "SwmmGym-v0",
        inp_path=str(swmm_test_inp),
        observation_spec=MODEL_OBSERVATION_SPEC,
        control_specs=[MODEL_CONTROL_TARGET],
        control_interval_sec=300,
        reward_fn=reward_fn,
        reward_signal_refs=["link.OR_SETTING.flow", "system.routing_stats.flooding"],
        step_info_signal_refs=["link.OR_SETTING.flow"],
        episode_summary_signal_refs=["system.routing_stats.flooding"],
        max_steps=1,
    )

    try:
        _obs, reset_info = env.reset()
        assert reset_info["reward_signal_refs"] == [
            "link.OR_SETTING.flow",
            "system.routing_stats.flooding",
        ]
        assert reset_info["step_info_signal_refs"] == ["link.OR_SETTING.flow"]
        assert reset_info["episode_summary_signal_refs"] == ["system.routing_stats.flooding"]

        _obs, reward, _terminated, truncated, info = env.step([0.5])
        assert isinstance(reward, float)
        payload = captured["payload"]
        assert "signals" in payload
        assert payload["signals"]["link.OR_SETTING.flow"] == pytest.approx(info["link.OR_SETTING.flow"])
        assert payload["signals"]["system.routing_stats.flooding"] == pytest.approx(
            info[INFO_FLOOD_VOL_TOTAL]
        )
        assert truncated is True
        summary = env.unwrapped._episode_state.summary
        assert summary is not None
        assert summary["system.routing_stats.flooding"] == pytest.approx(info[INFO_FLOOD_VOL_TOTAL])
    finally:
        env.close()


@pytest.mark.integration
def test_swmm_gym_metric_and_metric_reward_contract(swmm_test_inp) -> None:
    env = gym.make(
        "SwmmGym-v0",
        inp_path=str(swmm_test_inp),
        observation_spec=MODEL_OBSERVATION_SPEC,
        control_specs=[MODEL_CONTROL_TARGET],
        control_interval_sec=300,
        metrics=[
            signal.current_value("junction_depth", [signal.node("ST_ORIFICE").depth], aggregation="max"),
            signal.volume_from_cumulative(
                "flood_volume",
                [signal.node("ST_ORIFICE").flooding_volume],
            ).track_as_metric(),
        ],
        metric_reward=reward.weighted_step_penalty(
            junction_depth=2.0,
            scale=1000.0,
            action_delta_weight=0.1,
        ),
        max_steps=1,
    )

    try:
        _obs, reset_info = env.reset()
        assert reset_info["metrics"] == {"flood_volume": 0.0}
        assert reset_info["episode_metrics"] == {"flood_volume": 0.0}

        _obs, reward_value, _terminated, truncated, info = env.step([0.5])
        assert isinstance(reward_value, float)
        assert truncated is True
        assert set(info["metrics"]) == {"flood_volume"}
        assert set(info["episode_metrics"]) == {"flood_volume"}
        assert info["episode_metrics"]["flood_volume"] >= 0.0
        assert INFO_REWARD_TASK in info
        assert INFO_PEN_ACTION_DELTA in info
        summary = env.unwrapped._episode_state.summary
        assert summary is not None
        assert "episode_metrics" in summary
        assert "flood_volume" in summary["episode_metrics"]
    finally:
        env.close()


@pytest.mark.integration
def test_swmm_gym_tracks_control_action_change_count_without_reward_penalty(swmm_test_inp) -> None:
    def _zero_action_penalty_reward(payload: dict[str, Any]):
        return -float(payload["cso_volume"]), {
            INFO_REWARD_TASK: -float(payload["cso_volume"]),
            INFO_PEN_ACTION_DELTA: 0.0,
        }

    env = gym.make(
        "SwmmGym-v0",
        inp_path=str(swmm_test_inp),
        observation_spec=MODEL_OBSERVATION_SPEC,
        control_specs=[MODEL_CONTROL_TARGET],
        control_interval_sec=300,
        reward_fn=_zero_action_penalty_reward,
        max_steps=2,
    )

    try:
        env.reset()
        *_unused, info_1 = env.step([0.2])
        *_unused, info_2 = env.step([0.8])

        assert info_1[INFO_CONTROL_ACTION_CHANGE_COUNT] == 1.0
        assert info_2[INFO_CONTROL_ACTION_CHANGE_COUNT] == 1.0
        assert info_2[INFO_PEN_ACTION_DELTA] == 0.0
    finally:
        env.close()


@pytest.mark.integration
def test_swmm_gym_accepts_signal_based_observation_spec_and_builder_values(swmm_test_inp) -> None:
    env = gym.make(
        "SwmmGym-v0",
        inp_path=str(swmm_test_inp),
        observation_spec=[
            signal.node("ST_ORIFICE").depth,
            signal.link("OR_SETTING").flow,
            signal.system().rainfall,
        ],
        control_specs=[MODEL_CONTROL_TARGET],
        control_interval_sec=300,
    )

    try:
        obs, info = env.reset()
        assert obs.shape == (3,)
        assert info["observation_labels"] == [
            "node.ST_ORIFICE.depth",
            "link.OR_SETTING.flow",
            "system.rainfall",
        ]
    finally:
        env.close()
