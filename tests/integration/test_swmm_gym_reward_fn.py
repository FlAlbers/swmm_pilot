from __future__ import annotations

"""Integration tests for reward-function wiring and episode logging.

These tests focus on reward callbacks, reward extras in step info, and
agreement between accumulated step rewards and logged episode summaries.
"""

import csv
from pathlib import Path

import gymnasium as gym
import pytest

import swmm_pilot.env  # noqa: F401
from swmm_pilot.env.env_contract import (
    INFO_PEN_ACTION_DELTA,
    INFO_PEN_ACTION_MAG,
    INFO_REWARD_TASK,
)
from swmm_pilot.env.swmm_gym import ControlSpec
from swmm_pilot.logging.episode_logger import EpisodeLogger
from swmm_pilot.legacy_rewards import make_cso_penalty


def _write_astlingen_event_window_input(base_input: Path, tmp_path: Path) -> Path:
    """Materialize one rainy Astlingen event window for deterministic reward coverage."""

    lines = base_input.read_text(encoding="utf-8", errors="ignore").splitlines()
    replacements = {
        "START_DATE": "05/10/2000",
        "START_TIME": "10:00:00",
        "REPORT_START_DATE": "05/10/2000",
        "REPORT_START_TIME": "10:00:00",
        "END_DATE": "05/11/2000",
        "END_TIME": "18:00:00",
    }
    asset_dir = base_input.parent
    rewritten: list[str] = []
    for line in lines:
        stripped = line.strip()
        parts = stripped.split()
        if parts and parts[0] in replacements:
            key = parts[0]
            rewritten.append(f"{key:<20} {replacements[key]}")
            continue
        if "FILE" in stripped and '"' in line:
            prefix, _quote, remainder = line.partition('"')
            raw_path, quote2, suffix = remainder.partition('"')
            if quote2:
                asset_path = asset_dir / Path(raw_path).name
                rewritten.append(f'{prefix}"{asset_path.resolve()}"{suffix}')
                continue
        rewritten.append(line)

    event_input = tmp_path / "Astlingen_SWMM_reward_test.inp"
    event_input.write_text("\n".join(rewritten) + "\n", encoding="utf-8")
    return event_input


@pytest.mark.integration
def test_swmm_gym_reward_fn_workflow_uses_spec_based_obs_and_logging(
    astlingen_inp,
    astlingen_hotstart,
    tmp_path,
) -> None:
    # Reward-function integration only:
    # confirm reward callback wiring, reward extras in info, and that the
    # episode summary reward matches the accumulated step rewards.
    obs_node_ids = ["T1", "T2", "T3", "T4", "T5", "T6"]
    observation_spec = [
        *(f"node.{node_id}.depth" for node_id in obs_node_ids),
        *(f"node.{node_id}.flood_vol_delta" for node_id in obs_node_ids),
        "system.rainfall",
        "system.flood_vol_delta",
        "system.time_sin",
        "system.time_cos",
    ]
    cso_node_ids = ["T1", "T2", "T3", "T4", "T5", "T6", "CSO7", "CSO8", "CSO9", "CSO10"]
    reward_fn = make_cso_penalty(cso_node_ids=cso_node_ids, weight=1.0)
    event_input = _write_astlingen_event_window_input(Path(astlingen_inp), tmp_path)

    env = gym.make(
        "SwmmGym-v0",
        inp_path=str(event_input),
        hotstart_path=str(astlingen_hotstart),
        observation_spec=observation_spec,
        control_specs=[
            ControlSpec(
                asset_type="orifice",
                target_name="V3",
                control_field="setting",
                action_mode="continuous",
                bounds=(0.0, 1.0),
            )
        ],
        control_interval_sec=300,
        episode_artifact_mode="full",
        reward_fn=reward_fn,
    )

    step_log_path = tmp_path / "reward_fn_steps.csv"
    summary_log_path = tmp_path / "reward_fn_summary.csv"
    max_steps = 288  # 24 hours at 5-minute control intervals
    episode_reward = 0.0
    steps_run = 0
    saw_nonzero_reward = False
    min_reward = 0.0
    max_reward = 0.0

    try:
        obs, info = env.reset()
        assert obs.shape == (16,)

        logger = EpisodeLogger(
            step_log_path=str(step_log_path),
            summary_log_path=str(summary_log_path),
            extra_step_fields=["swmm_time", "flood_vol_total", "max_depth"],
            max_fields=["max_depth"],
        )
        logger.start()

        for step_idx in range(max_steps):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            steps_run += 1
            saw_nonzero_reward = saw_nonzero_reward or reward != 0.0
            min_reward = min(min_reward, reward)
            max_reward = max(max_reward, reward)

            assert isinstance(reward, float)
            assert INFO_REWARD_TASK in info
            assert INFO_PEN_ACTION_MAG in info
            assert INFO_PEN_ACTION_DELTA in info

            logger.log_step(
                step=step_idx,
                swmm_time=info.get("swmm_time"),
                raw_action=action,
                decoded_action=env.unwrapped._last_action.copy() if env.unwrapped._last_action is not None else None,
                obs=obs,
                reward=reward,
                terminated=terminated,
                truncated=truncated,
                extra={
                    "swmm_time": info.get("swmm_time"),
                    "flood_vol_total": info.get("flood_vol_total"),
                    "max_depth": info.get("max_node_depth"),
                },
            )
            if terminated or truncated:
                break

        logger.finalize()

        assert steps_run > 0
        assert saw_nonzero_reward, "Reward function never produced a non-zero reward in the test window"
        assert step_log_path.exists()
        assert summary_log_path.exists()

        with step_log_path.open(newline="", encoding="utf-8") as fp:
            step_rows = list(csv.DictReader(fp))
        assert len(step_rows) == steps_run
        assert "raw_action" in step_rows[0]
        assert "decoded_action" in step_rows[0]
        assert "flood_vol_total" in step_rows[0]

        with summary_log_path.open(newline="", encoding="utf-8") as fp:
            summary_rows = list(csv.DictReader(fp))
        assert len(summary_rows) == 1
        assert float(summary_rows[0]["episode_reward"]) == pytest.approx(episode_reward)

        print(
            "swmm_gym_reward_fn_summary",
            {
                "steps_run": steps_run,
                "episode_reward": round(episode_reward, 6),
                "saw_nonzero_reward": saw_nonzero_reward,
                "min_reward": round(min_reward, 6),
                "max_reward": round(max_reward, 6),
                "observation_count": len(obs),
            },
        )
    finally:
        env.close()
