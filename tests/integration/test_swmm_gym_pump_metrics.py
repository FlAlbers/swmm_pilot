from __future__ import annotations

"""Integration tests for derived pump-metric observations."""

import math

import gymnasium as gym
import pytest

import swmm_pilot.env  # noqa: F401
from swmm_pilot.env.swmm_gym import ControlSpec


PUMP_ID = "P_SETTING"


@pytest.mark.integration
def test_swmm_gym_pump_metrics_are_finite_and_consistent(swmm_test_inp) -> None:
    # Live integration check for derived pump metrics. Keep these as lazy
    # observation features without env-managed cumulative bookkeeping.
    max_steps = 288  # 24 hours at 5-minute control intervals
    obs_spec = [
        f"link.{PUMP_ID}.pump_flow",
        f"link.{PUMP_ID}.pump_current_setting",
        f"link.{PUMP_ID}.pump_target_setting",
        f"link.{PUMP_ID}.pump_head_gain",
        f"link.{PUMP_ID}.pump_hydraulic_power",
        "system.time_sin",
        "system.time_cos",
    ]

    env = gym.make(
        "SwmmGym-v0",
        inp_path=str(swmm_test_inp),
        control_specs=[
            ControlSpec(
                asset_type="pump",
                target_name=PUMP_ID,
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
        labels = info["observation_labels"]
        index_by_label = {label: idx for idx, label in enumerate(labels)}

        # Confirm the selected spec produced the expected flattened feature labels.
        for label in [
            f"link.{PUMP_ID}.pump_flow",
            f"link.{PUMP_ID}.pump_current_setting",
            f"link.{PUMP_ID}.pump_target_setting",
            f"link.{PUMP_ID}.pump_head_gain",
            f"link.{PUMP_ID}.pump_hydraulic_power",
        ]:
            assert label in index_by_label

        max_abs_power = 0.0
        saw_active_setting = False
        final_metrics: dict[str, float] | None = None
        steps_run = 0
        for _ in range(max_steps):
            # Run long enough to pass through periods where the pump is actually active.
            obs, _, terminated, truncated, _ = env.step([1.0])
            steps_run += 1

            pump_flow = float(obs[index_by_label[f"link.{PUMP_ID}.pump_flow"]])
            pump_current_setting = float(
                obs[index_by_label[f"link.{PUMP_ID}.pump_current_setting"]]
            )
            pump_target_setting = float(
                obs[index_by_label[f"link.{PUMP_ID}.pump_target_setting"]]
            )
            pump_head_gain = float(obs[index_by_label[f"link.{PUMP_ID}.pump_head_gain"]])
            pump_hydraulic_power = float(
                obs[index_by_label[f"link.{PUMP_ID}.pump_hydraulic_power"]]
            )

            assert math.isfinite(pump_flow)
            assert math.isfinite(pump_current_setting)
            assert math.isfinite(pump_target_setting)
            assert math.isfinite(pump_head_gain)
            assert math.isfinite(pump_hydraulic_power)
            assert 0.0 <= pump_current_setting <= 1.0
            assert 0.0 <= pump_target_setting <= 1.0

            max_abs_power = max(max_abs_power, abs(pump_hydraulic_power))
            saw_active_setting = saw_active_setting or pump_current_setting > 0.0
            final_metrics = {
                "pump_flow": pump_flow,
                "pump_current_setting": pump_current_setting,
                "pump_target_setting": pump_target_setting,
                "pump_head_gain": pump_head_gain,
                "pump_hydraulic_power": pump_hydraulic_power,
            }

            if terminated or truncated:
                break

        assert saw_active_setting, "Pump never reported an active setting during the test window"
        print(
            "pump_metrics_summary",
            {
                "steps_run": steps_run,
                "saw_active_setting": saw_active_setting,
                "max_abs_power": max_abs_power,
                **(final_metrics or {}),
            },
        )
    finally:
        env.close()
