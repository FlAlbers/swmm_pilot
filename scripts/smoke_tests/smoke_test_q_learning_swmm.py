"""Manual workflow check using a minimal Q-learning loop with discretized observations."""

from __future__ import annotations

import random
from pathlib import Path

import matplotlib.pyplot as plt

import gymnasium as gym
import numpy as np

# Import registers SwmmGym-v0 via swmm_pilot.env __init__ side effects.
import swmm_pilot.env  # noqa: F401
from scripts.smoke_tests._shared import print_result, resolve_smoke_astlingen_input
from swmm_pilot.env.signal_registry import spec_labels
from swmm_pilot.env.swmm_gym import ControlSpec
from swmm_pilot.logging.episode_logger import EpisodeLogger
from swmm_pilot.legacy_rewards import make_cso_penalty


def discretize(value: float, vmin: float, vmax: float, bins: int) -> int:
    """Map a continuous value to a discrete bin index."""
    if value <= vmin:
        return 0
    if value >= vmax:
        return bins - 1
    width = (vmax - vmin) / bins
    return int((value - vmin) / width)


def main() -> None:
    # Environment config (adjust for your model).
    inp_path = str(resolve_smoke_astlingen_input())
    actuator_ids = ["V3", "V4", "V5", "V6"]
    control_specs = [
        ControlSpec(
            asset_type="orifice",
            target_name=link_id,
            control_field="setting",
            action_mode="discrete",
            discrete_values=(0.0, 0.5, 1.0),
        )
        for link_id in actuator_ids
    ]
    control_interval_sec = 300


    # CSO penalty reward (scaled).
    cso_node_ids = ["T1", "T2", "T3", "T4", "T5", "T6", "CSO7", "CSO8", "CSO9", "CSO10"]
    reward_fn = make_cso_penalty(cso_node_ids=cso_node_ids, weight=1.0, scale=1000.0)

    # Discretization settings.
    depth_min = 0.0
    depth_max = 15.0
    depth_bins = 5

    # Q-learning hyperparameters.
    episodes = 10
    max_steps = 500
    alpha = 0.1
    gamma = 0.99
    epsilon = 0.2
    epsilon_decay = 0.99
    min_epsilon = 0.05
    observation_spec = [
        *(f"node.{node_id}.depth" for node_id in ["T1", "T2", "T3", "T4", "T5", "T6"]),
        *(f"node.{node_id}.flood_vol_delta" for node_id in ["T1", "T2", "T3", "T4", "T5", "T6"]),
        "system.rainfall",
        "system.flood_vol_delta",
        "system.time_sin",
        "system.time_cos",
    ]

    env = gym.make(
        "SwmmGym-v0",
        inp_path=inp_path,
        observation_spec=observation_spec,
        control_specs=control_specs,
        log_dir="runs/q_learning",
        episode_artifact_mode="full",
        control_interval_sec=control_interval_sec,
        discrete_steps=3,
        reward_fn=reward_fn,
    )

    # Joint action space size for 4 links with 3 steps each = 3^4 = 81.
    n_actions = int(np.prod(env.action_space.nvec))
    obs_state_dims = 6
    n_states = depth_bins ** obs_state_dims
    q = np.zeros((n_states, n_actions), dtype=np.float32)

    def obs_to_state(obs: dict) -> int:
        depth_obs = obs[:obs_state_dims]
        bins = [
            discretize(val, depth_min, depth_max, depth_bins)
            for val in depth_obs[:obs_state_dims]
        ]
        state = 0
        for b in bins:
            state = state * depth_bins + b
        return state

    def action_index_to_vector(action_idx: int) -> np.ndarray:
        """Map a flat action index to a MultiDiscrete action vector."""
        vec = []
        base = int(env.action_space.nvec[0])
        for _ in range(len(actuator_ids)):
            vec.append(action_idx % base)
            action_idx //= base
        return np.array(list(reversed(vec)), dtype=np.int64)

    def heuristic_action() -> np.ndarray:
        """Default policy: open all."""
        return np.full(len(actuator_ids), 2, dtype=np.int64)

    run_dir = Path("runs/q_learning")
    run_dir.mkdir(parents=True, exist_ok=True)
    obs_labels = spec_labels(observation_spec)
    summary_log_path = run_dir / "episode_summary.csv"
    episode_returns = []

    for ep in range(episodes):
        obs, info = env.reset()
        logger = EpisodeLogger(
            step_log_path=str(run_dir / f"episode_{ep:03d}_steps.csv"),
            summary_log_path=str(summary_log_path),
            extra_step_fields=["swmm_time", "flood_vol_delta", "flood_vol_total", "max_depth"],
            obs_labels=obs_labels,
            sum_fields=["flood_vol_delta"],
            max_fields=["flood_vol_total", "max_depth"],
            last_fields=["event_id"],
            summary_meta={
                "episode_index": ep,
                "event_id": info.get("event_id"),
                "episode_artifact_mode": info.get("episode_artifact_mode"),
                "seed": info.get("seed"),
            },
        )
        logger.start()
        state = obs_to_state(obs)
        total_reward = 0.0

        for step in range(max_steps):
            # Default policy: open all.
            action = heuristic_action()
            action_idx = int(
                np.ravel_multi_index(action, env.action_space.nvec, mode="clip")
            )

            # Use epsilon-greedy on Q-values.
            if random.random() < epsilon:
                action = env.action_space.sample()
                action_idx = int(
                    np.ravel_multi_index(action, env.action_space.nvec, mode="clip")
                )
            else:
                action_idx = int(np.argmax(q[state]))
                action = action_index_to_vector(action_idx)

            obs, reward, terminated, truncated, info = env.step(action)
            next_state = obs_to_state(obs)

            best_next = np.max(q[next_state])
            q[state, action_idx] = (1 - alpha) * q[state, action_idx] + alpha * (
                reward + gamma * best_next
            )

            total_reward += reward
            logger.log_step(
                step=step,
                swmm_time=info.get("swmm_time"),
                raw_action=action,
                decoded_action=env.unwrapped._last_action.copy() if env.unwrapped._last_action is not None else None,
                obs=obs,
                reward=reward,
                terminated=terminated,
                truncated=truncated,
                extra={
                    "swmm_time": info.get("swmm_time"),
                    "flood_vol_delta": info.get("flood_vol_delta"),
                    "flood_vol_total": info.get("flood_vol_total"),
                    "max_depth": info.get("max_node_depth"),
                },
            )
            state = next_state

            if terminated or truncated:
                break

        logger.finalize()
        epsilon = max(min_epsilon, epsilon * epsilon_decay)
        print(f"episode {ep} reward: {total_reward:.3f} epsilon: {epsilon:.3f}")
        episode_returns.append(total_reward)

    env.close()

    # Save a simple learning curve plot.
    plt.figure(figsize=(8, 4))
    plt.plot(episode_returns, label="episode return")
    plt.xlabel("Episode")
    plt.ylabel("Return")
    plt.title("Q-learning: Episode Returns")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(run_dir / "q_learning_returns.png")
    print_result("smoke_test_q_learning_swmm", episodes=len(episode_returns))


if __name__ == "__main__":
    main()
