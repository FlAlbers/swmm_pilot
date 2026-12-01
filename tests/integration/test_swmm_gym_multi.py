from __future__ import annotations

"""Integration tests for multi-process SwmmGym startup and stepping.

These tests exercise the env across multiple spawned Python processes to catch
process-safety regressions in the PySWMM-backed runtime path.
"""

import multiprocessing as mp
from pathlib import Path

import gymnasium as gym
import pytest

import swmm_pilot.env  # noqa: F401
from swmm_pilot.env.swmm_gym import ControlSpec


def _run_one_env(inp_path: str, worker_id: int, result_queue) -> None:
    # Worker target for a minimal parallel env health check.
    observation_spec = [
        "node.ST_ORIFICE.depth",
        "node.ST_ORIFICE.flood_vol_delta",
        "link.OR_SETTING.flow",
        "system.rainfall",
        "system.flood_vol_delta",
        "system.time_sin",
        "system.time_cos",
    ]

    env = gym.make(
        "SwmmGym-v0",
        inp_path=inp_path,
        observation_spec=observation_spec,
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
        episode_artifact_mode="full",
    )
    try:
        obs, reset_info = env.reset()
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        result_queue.put(
            {
                "worker_id": worker_id,
                "obs_shape": tuple(obs.shape),
                "reward": float(reward),
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "has_observation_labels": "observation_labels" in reset_info,
            }
        )
    finally:
        env.close()


@pytest.mark.integration
def test_swmm_gym_can_run_in_multiple_processes(swmm_test_inp: Path) -> None:
    # Minimal parallel-run check to catch process-safety regressions in env startup/step.
    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()
    processes = [
        ctx.Process(target=_run_one_env, args=(str(swmm_test_inp), worker_id, result_queue))
        for worker_id in range(2)
    ]

    for process in processes:
        process.start()

    for process in processes:
        process.join(timeout=120)

    results = []
    while not result_queue.empty():
        results.append(result_queue.get())

    assert len(results) == 2, f"Expected 2 worker results, got {len(results)}"
    assert all(result["obs_shape"] == (7,) for result in results)
    assert all(result["has_observation_labels"] for result in results)
    assert all(process.exitcode == 0 for process in processes)

    print("swmm_gym_multi_summary", {"worker_count": len(results), "results": results})
