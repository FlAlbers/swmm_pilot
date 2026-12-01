"""Simple FrozenLake test to learn Gymnasium basics."""

from __future__ import annotations

import gymnasium as gym


def main() -> None:
    # Use deterministic (non-slippery) FrozenLake for clarity.
    env = gym.make("FrozenLake-v1", is_slippery=False, render_mode="human")
    obs, info = env.reset()
    print("reset obs:", obs)
    print("reset info:", info)

    done = False
    step_idx = 0
    while not done and step_idx < 20:
        env.render()
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        print(f"step {step_idx} action:", action)
        print(f"step {step_idx} obs:", obs)
        print(f"step {step_idx} reward:", reward)
        print(f"step {step_idx} done:", terminated or truncated)
        done = terminated or truncated
        step_idx += 1

    env.close()


if __name__ == "__main__":
    main()
