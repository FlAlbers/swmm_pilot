"""Internal reward helpers for SwmmGym runtime support."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from swmm_pilot.env.env_contract import (
    INFO_PEN_ACTION_DELTA,
    INFO_PEN_ACTION_MAG,
    INFO_REWARD_ACTION_DELTA_PENALTY,
    INFO_REWARD_ACTION_MAG_PENALTY,
    INFO_REWARD_ACTION_PENALTY,
    INFO_REWARD_TASK,
)
from swmm_pilot.reward_builder import WeightedStepPenaltySpec


def action_distance(action: Any, previous_action: Any) -> float:
    """Return L1 distance between two action vectors."""
    current = np.asarray(action, dtype=float)
    previous = np.asarray(previous_action, dtype=float)
    return float(np.sum(np.abs(current - previous)))


@dataclass
class WeightedStepPenaltyRuntime:
    """Evaluate a metric-driven step-penalty reward."""

    spec: WeightedStepPenaltySpec
    previous_action: Any = None

    def reset(self) -> None:
        self.previous_action = None

    def step(self, metrics: Mapping[str, float], action: Any | None = None) -> tuple[float, dict[str, float]]:
        """Return reward and reward-related info extras for one step."""
        task_penalty = 0.0
        for metric_name, weight in self.spec.weights.items():
            if metric_name not in metrics:
                raise KeyError(
                    f"Reward references unknown metric {metric_name!r}. "
                    f"Available metrics: {sorted(metrics)}"
                )
            task_penalty += float(weight) * float(metrics[metric_name])

        action_delta = 0.0
        if self.spec.action_delta_weight > 0.0 and action is not None:
            if self.previous_action is not None:
                action_delta = action_distance(action, self.previous_action)
            self.previous_action = np.asarray(action, dtype=float).copy()
        elif action is not None:
            self.previous_action = np.asarray(action, dtype=float).copy()

        task_reward = -task_penalty / self.spec.scale
        action_delta_penalty = -(
            self.spec.action_delta_weight * action_delta
        ) / self.spec.scale
        reward = float(task_reward + action_delta_penalty)

        if self.spec.clip_min is not None:
            reward = max(self.spec.clip_min, reward)
        if self.spec.clip_max is not None:
            reward = min(self.spec.clip_max, reward)

        extras = {
            INFO_REWARD_TASK: float(task_reward),
            INFO_PEN_ACTION_MAG: 0.0,
            INFO_PEN_ACTION_DELTA: float(action_delta),
            INFO_REWARD_ACTION_PENALTY: float(action_delta_penalty),
            INFO_REWARD_ACTION_MAG_PENALTY: 0.0,
            INFO_REWARD_ACTION_DELTA_PENALTY: float(action_delta_penalty),
        }
        return float(reward), extras


__all__ = [
    "WeightedStepPenaltyRuntime",
    "action_distance",
]
