from __future__ import annotations

"""Integration tests for structured observation-spec execution.

These tests confirm that explicit observation/logging specs produce stable flat
feature vectors and the expected label metadata at runtime.
"""

import gymnasium as gym
import numpy as np
import pytest

from swmm_pilot import signal
import swmm_pilot.env  # noqa: F401
from swmm_pilot.env.signal_registry import supported_attributes
from swmm_pilot.env.swmm_gym import ControlSpec


@pytest.mark.integration
def test_swmm_gym_observation_spec_returns_flat_features(swmm_test_inp) -> None:
    # First verify that the registry advertises derived pump-power metadata.
    link_attributes = supported_attributes("link")
    pump_power = next(
        row for row in link_attributes if row["canonical_name"] == "pump_hydraulic_power"
    )
    assert pump_power["source"] == "derived"
    assert pump_power["restricted"] is True

    obs_spec = [
        "node.ST_ORIFICE.depth",
        "node.ST_ORIFICE.head",
        "link.OR_SETTING.flow",
        "system.rainfall",
        "system.flood_vol_delta",
        "system.time_sin",
        "system.time_cos",
    ]
    log_spec = [
        "node.ST_ORIFICE.depth",
        "link.OR_SETTING.flow",
        "system.flood_vol_total",
    ]

    # Supplying an explicit observation spec should produce a stable flat
    # feature vector from the current structured env API.
    env = gym.make(
        "SwmmGym-v0",
        inp_path=str(swmm_test_inp),
        control_specs=[
            ControlSpec(
                asset_type="orifice",
                target_name="OR_SETTING",
                control_field="setting",
                action_mode="continuous",
                bounds=(0.0, 1.0),
            )
        ],
        observation_spec=obs_spec,
        log_spec=log_spec,
        control_interval_sec=300,
        episode_artifact_mode="none",
    )
    try:
        # This spec expands to 7 scalar values:
        # 2 node features + 1 link feature + 4 system features.
        obs, info = env.reset()
        assert obs.shape == (7,)
        assert "observation_labels" in info
        assert len(info["observation_labels"]) == 7

        # The flat feature shape should remain stable after stepping the env.
        obs, reward, terminated, truncated, info = env.step([0.5])
        assert obs.shape == (7,)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
    finally:
        env.close()


@pytest.mark.integration
def test_swmm_gym_observation_spec_supports_normalized_signals(swmm_test_inp) -> None:
    obs_spec = [
        signal.node("ST_ORIFICE").depth.normalized(
            scale=2.0,
            center=0.0,
            clip=(0.0, 1.0),
            label="ST_ORIFICE_depth_norm",
        ),
        signal.system().time_sin,
    ]

    env = gym.make(
        "SwmmGym-v0",
        inp_path=str(swmm_test_inp),
        control_specs=[
            ControlSpec(
                asset_type="orifice",
                target_name="OR_SETTING",
                control_field="setting",
                action_mode="continuous",
                bounds=(0.0, 1.0),
            )
        ],
        observation_spec=obs_spec,
        control_interval_sec=300,
        episode_artifact_mode="none",
    )
    try:
        obs, info = env.reset()

        assert info["observation_labels"] == ["ST_ORIFICE_depth_norm", "system.time_sin"]
        assert obs.shape == (2,)
        assert np.isfinite(obs).all()
        assert env.observation_space.low.tolist() == [0.0, -float("inf")]
        assert env.observation_space.high.tolist() == [1.0, float("inf")]
        assert env.unwrapped.observation_spec[0].as_dict()["source"] == "node.ST_ORIFICE.depth"
    finally:
        env.close()
