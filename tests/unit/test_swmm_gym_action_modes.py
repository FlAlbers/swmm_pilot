from __future__ import annotations

"""Unit tests for SwmmGym action-space construction and decode/apply logic.

These tests cover the different action-mode families, mixed control-target
layouts, and the runtime application branches for supported target kinds.
"""

import gymnasium as gym
import numpy as np
import pytest

from swmm_pilot.env.swmm_gym import ControlSpec, SwmmGym


def _observation_spec() -> list[str]:
    return [
        "node.ST_ORIFICE.depth",
        "node.ST_ORIFICE.flood_vol_delta",
        "link.OR_SETTING.flow",
        "system.rainfall",
        "system.flood_vol_delta",
        "system.time_sin",
        "system.time_cos",
    ]


def _setting_targets(*modes: str, discrete_steps: int = 4) -> list[ControlSpec]:
    pools = {
        "continuous": (("orifice", "OR_SETTING"), ("weir", "W_SETTING"), ("outlet", "OUT_SETTING")),
        "binary": (("conduit", "C_STATUS"), ("pump", "P_STATUS")),
        "discrete": (("pump", "P_SETTING"), ("outlet", "OUT_SETTING"), ("orifice", "OR_SETTING")),
    }
    offsets = {"continuous": 0, "binary": 0, "discrete": 0}
    targets: list[ControlSpec] = []
    for mode in modes:
        asset_type, target_name = pools[mode][offsets[mode]]
        offsets[mode] += 1
        if mode == "continuous":
            targets.append(
                ControlSpec(
                    asset_type=asset_type,
                    target_name=target_name,
                    control_field="setting" if asset_type != "conduit" else "status",
                    action_mode=mode,
                    bounds=(0.0, 1.0),
                )
            )
        elif mode == "binary":
            targets.append(
                ControlSpec(
                    asset_type=asset_type,
                    target_name=target_name,
                    control_field="status" if asset_type in {"conduit", "pump"} else "setting",
                    action_mode=mode,
                    discrete_values=(0.0, 1.0),
                )
            )
        else:
            targets.append(
                ControlSpec(
                    asset_type=asset_type,
                    target_name=target_name,
                    control_field="setting",
                    action_mode=mode,
                    discrete_values=tuple(np.linspace(0.0, 1.0, num=discrete_steps)),
                )
            )
    return targets


def test_swmm_gym_builds_continuous_action_space(swmm_test_inp) -> None:
    # Uniform continuous targets should collapse to one Box action space.
    env = SwmmGym(
        inp_path=str(swmm_test_inp),
        observation_spec=_observation_spec(),
        control_specs=_setting_targets("continuous", "continuous"),
    )
    try:
        assert isinstance(env.action_space, gym.spaces.Box)
        assert env.action_space.shape == (2,)
        assert env._action_modes_per_link == ["continuous", "continuous"]
    finally:
        env.close()


def test_swmm_gym_builds_binary_action_space(swmm_test_inp) -> None:
    # Uniform binary targets should collapse to one MultiBinary action space.
    env = SwmmGym(
        inp_path=str(swmm_test_inp),
        observation_spec=_observation_spec(),
        control_specs=_setting_targets("binary", "binary"),
    )
    try:
        assert isinstance(env.action_space, gym.spaces.MultiBinary)
        assert env.action_space.n == 2
        assert env._action_modes_per_link == ["binary", "binary"]
    finally:
        env.close()


def test_swmm_gym_builds_discrete_action_space(swmm_test_inp) -> None:
    # Uniform discrete targets should collapse to one MultiDiscrete action space.
    env = SwmmGym(
        inp_path=str(swmm_test_inp),
        observation_spec=_observation_spec(),
        control_specs=_setting_targets("discrete", "discrete", discrete_steps=4),
        discrete_steps=4,
    )
    try:
        assert isinstance(env.action_space, gym.spaces.MultiDiscrete)
        assert np.array_equal(env.action_space.nvec, np.array([4, 4]))
        assert env._action_modes_per_link == ["discrete", "discrete"]
    finally:
        env.close()


def test_swmm_gym_keeps_legacy_positional_arguments(swmm_test_inp) -> None:
    env = SwmmGym(str(swmm_test_inp), _observation_spec(), None, True, 300)
    try:
        assert env.include_prev_action is True
        assert env.control_interval_sec == 300
        assert env.action_encoding == "per_target"
    finally:
        env.close()


def test_swmm_gym_builds_joint_discrete_action_space(swmm_test_inp) -> None:
    env = SwmmGym(
        inp_path=str(swmm_test_inp),
        observation_spec=_observation_spec(),
        control_specs=_setting_targets(
            "discrete",
            "discrete",
            "discrete",
            discrete_steps=3,
        ),
        discrete_steps=3,
        action_encoding="joint_discrete",
    )
    try:
        assert isinstance(env.action_space, gym.spaces.Discrete)
        assert env.action_space.n == 27
        assert env._decode_action(0).tolist() == pytest.approx([0.0, 0.0, 0.0])
        assert env._decode_action(1).tolist() == pytest.approx([0.5, 0.0, 0.0])
        assert env._decode_action(3).tolist() == pytest.approx([0.0, 0.5, 0.0])
        assert env._decode_action(26).tolist() == pytest.approx([1.0, 1.0, 1.0])
    finally:
        env.close()


def test_swmm_gym_rejects_joint_discrete_with_continuous_targets(swmm_test_inp) -> None:
    with pytest.raises(ValueError, match="requires only binary/discrete"):
        SwmmGym(
            inp_path=str(swmm_test_inp),
            observation_spec=_observation_spec(),
            control_specs=_setting_targets("discrete", "continuous"),
            action_encoding="joint_discrete",
        )


def test_swmm_gym_builds_mixed_action_space(swmm_test_inp) -> None:
    # Mixed target modes should preserve per-target spaces inside a Tuple action space.
    env = SwmmGym(
        inp_path=str(swmm_test_inp),
        observation_spec=_observation_spec(),
        control_specs=_setting_targets("binary", "discrete", "continuous", discrete_steps=5),
        discrete_steps=5,
    )
    try:
        assert isinstance(env.action_space, gym.spaces.Tuple)
        assert len(env.action_space.spaces) == 3
        assert isinstance(env.action_space.spaces[0], gym.spaces.MultiBinary)
        assert isinstance(env.action_space.spaces[1], gym.spaces.Discrete)
        assert isinstance(env.action_space.spaces[2], gym.spaces.Box)
        assert env._action_modes_per_link == ["binary", "discrete", "continuous"]
    finally:
        env.close()


def test_swmm_gym_builds_structured_control_target_action_space(swmm_test_inp) -> None:
    # Structured heterogeneous targets should map to the matching ordered action subspaces.
    env = SwmmGym(
        inp_path=str(swmm_test_inp),
        observation_spec=_observation_spec(),
        control_specs=[
            ControlSpec(
                asset_type="orifice",
                target_name="OR_SETTING",
                control_field="setting",
                action_mode="continuous",
                bounds=(0.0, 1.0),
            ),
            ControlSpec(
                asset_type="pump",
                target_name="P_SETTING",
                control_field="setting",
                action_mode="discrete",
                discrete_values=(0.0, 0.5, 1.0),
            ),
            ControlSpec(
                asset_type="pump",
                target_name="P_STATUS",
                control_field="status",
                action_mode="binary",
                discrete_values=(0.0, 1.0),
            ),
        ],
    )
    try:
        assert isinstance(env.action_space, gym.spaces.Tuple)
        assert len(env.action_space.spaces) == 3
        assert isinstance(env.action_space.spaces[0], gym.spaces.Box)
        assert isinstance(env.action_space.spaces[1], gym.spaces.Discrete)
        assert isinstance(env.action_space.spaces[2], gym.spaces.MultiBinary)
        assert env._action_modes_per_link == ["continuous", "discrete", "binary"]
    finally:
        env.close()


def test_swmm_gym_decodes_non_uniform_discrete_values(swmm_test_inp) -> None:
    # Discrete decode should honor explicit setpoints and clip out-of-range indices.
    env = SwmmGym(
        inp_path=str(swmm_test_inp),
        observation_spec=_observation_spec(),
        control_specs=[
            ControlSpec(
                asset_type="pump",
                target_name="P_SETTING",
                control_field="setting",
                action_mode="discrete",
                discrete_values=(0.0, 0.2, 0.9),
            )
        ],
    )
    try:
        assert env._decode_action([0]).tolist() == pytest.approx([0.0])
        assert env._decode_action([1]).tolist() == pytest.approx([0.2])
        assert env._decode_action([2]).tolist() == pytest.approx([0.9])
        # Discrete indices are clipped at the action-decoding boundary.
        assert env._decode_action([7]).tolist() == pytest.approx([0.9])
    finally:
        env.close()


@pytest.mark.parametrize(
    ("target", "raw_value", "expected"),
    [
        # Binary conduit status should clip to its OPEN/CLOSED endpoints.
        (
            ControlSpec(
                asset_type="conduit",
                target_name="C_STATUS",
                control_field="status",
                action_mode="binary",
                discrete_values=(0.0, 1.0),
            ),
            1.7,
            1.0,
        ),
        # Continuous pump settings should pass through when inside bounds.
        (
            ControlSpec(
                asset_type="pump",
                target_name="P_SETTING",
                control_field="setting",
                action_mode="continuous",
                bounds=(0.0, 2.0),
            ),
            1.4,
            1.4,
        ),
        # Continuous orifice settings should clip at the configured upper bound.
        (
            ControlSpec(
                asset_type="orifice",
                target_name="OR_SETTING",
                control_field="setting",
                action_mode="continuous",
                bounds=(0.0, 1.0),
            ),
            2.0,
            1.0,
        ),
    ],
)
def test_swmm_gym_applies_runtime_branch_per_control_target_kind(
    swmm_test_inp, target: ControlSpec, raw_value: float, expected: float
) -> None:
    # Runtime application should dispatch through the correct target-kind branch.
    class _FakeLink:
        def __init__(self) -> None:
            self.target_setting = None

    env = SwmmGym(
        inp_path=str(swmm_test_inp),
        observation_spec=_observation_spec(),
        control_specs=[target],
    )
    try:
        env._links = {target.target_name: _FakeLink()}
        env._apply_control_target(target, raw_value)
        assert env._links[target.target_name].target_setting == expected
    finally:
        env.close()
