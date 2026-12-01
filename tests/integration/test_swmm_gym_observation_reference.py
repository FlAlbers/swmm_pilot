from __future__ import annotations

"""Integration test for native observation values against live env state.

This test validates a reasonable cross-section of node, link, and system
features by comparing the flattened observation vector against direct reads
from the active PySWMM-backed env state. It intentionally excludes derived
features so the oracle stays simple and focused on registry wiring.
"""

import gymnasium as gym
import numpy as np
import pytest

import swmm_pilot.env  # noqa: F401
from swmm_pilot.env.signal_registry import spec_labels
from swmm_pilot.env.swmm_gym import ControlSpec


REFERENCE_OBSERVATION_SPEC = [
    "node.ST_CONDUIT.depth",
    "node.ST_CONDUIT.head",
    "node.ST_CONDUIT.flooding",
    "node.ST_CONDUIT.total_inflow",
    "node.ST_CONDUIT.total_outflow",
    "node.ST_CONDUIT.volume",
    "link.C_STATUS.flow",
    "link.C_STATUS.depth",
    "link.C_STATUS.volume",
    "link.C_STATUS.froude",
    "system.rainfall",
    "system.runoff",
    "system.evaporation",
    "system.infiltration",
]


def _native_reference_values(env) -> dict[str, float]:
    # Build a direct reference map from the live PySWMM-backed env state.
    runoff_stats = env._system_stats.runoff_stats if env._system_stats is not None else {}
    return {
        "node.ST_CONDUIT.depth": float(env._nodes["ST_CONDUIT"].depth),
        "node.ST_CONDUIT.head": float(env._nodes["ST_CONDUIT"].head),
        "node.ST_CONDUIT.flooding": float(getattr(env._nodes["ST_CONDUIT"], "flooding", 0.0) or 0.0),
        "node.ST_CONDUIT.total_inflow": float(getattr(env._nodes["ST_CONDUIT"], "total_inflow", 0.0) or 0.0),
        "node.ST_CONDUIT.total_outflow": float(getattr(env._nodes["ST_CONDUIT"], "total_outflow", 0.0) or 0.0),
        "node.ST_CONDUIT.volume": float(getattr(env._nodes["ST_CONDUIT"], "volume", 0.0) or 0.0),
        "link.C_STATUS.flow": float(env._links["C_STATUS"].flow),
        "link.C_STATUS.depth": float(getattr(env._links["C_STATUS"], "depth", 0.0) or 0.0),
        "link.C_STATUS.volume": float(getattr(env._links["C_STATUS"], "volume", 0.0) or 0.0),
        "link.C_STATUS.froude": float(getattr(env._links["C_STATUS"], "froude", 0.0) or 0.0),
        "system.rainfall": float(env._get_system_rainfall()),
        "system.runoff": float(runoff_stats.get("runoff", 0.0)),
        "system.evaporation": float(runoff_stats.get("evaporation", 0.0)),
        "system.infiltration": float(runoff_stats.get("infiltration", 0.0)),
    }


def _assert_matches_native_reference(obs: np.ndarray, labels: list[str], env) -> None:
    # Compare the flattened observation vector against direct native reads.
    reference = _native_reference_values(env)
    expected = np.asarray([reference[label] for label in labels], dtype=np.float32)
    np.testing.assert_allclose(obs, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.integration
def test_swmm_gym_native_observations_match_live_reference(swmm_test_inp) -> None:
    # Reset and several rollout steps should match direct native reads from the live env.
    env = gym.make(
        "SwmmGym-v0",
        inp_path=str(swmm_test_inp),
        observation_spec=REFERENCE_OBSERVATION_SPEC,
        control_specs=[
            ControlSpec(
                asset_type="orifice",
                target_name="OR_SETTING",
                control_field="setting",
                action_mode="continuous",
                bounds=(0.0, 1.0),
            )
        ],
        control_interval_sec=300,
    )

    try:
        obs, info = env.reset(seed=123)
        labels = info["observation_labels"]
        assert labels == spec_labels(REFERENCE_OBSERVATION_SPEC)
        _assert_matches_native_reference(obs, labels, env.unwrapped)
        rainfall_seen = bool(env.unwrapped._get_system_rainfall() > 0.0)

        for _ in range(100):
            obs, _reward, terminated, truncated, info = env.step([0.5])
            _assert_matches_native_reference(obs, labels, env.unwrapped)
            rainfall_seen = rainfall_seen or bool(env.unwrapped._get_system_rainfall() > 0.0)
            if terminated or truncated:
                break

        assert rainfall_seen, "Reference rollout never reached a timestep with active rainfall."
    finally:
        env.close()
