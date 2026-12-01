"""Legacy reward helpers for SWMM control tasks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

from swmm_pilot.env.env_contract import (
    INFO_PEN_ACTION_DELTA,
    INFO_PEN_ACTION_MAG,
    INFO_REWARD_ACTION_DELTA_PENALTY,
    INFO_REWARD_ACTION_MAG_PENALTY,
    INFO_REWARD_ACTION_PENALTY,
    INFO_REWARD_TASK,
)


def _zero_action_reward_penalties() -> dict[str, float]:
    return {
        INFO_REWARD_ACTION_PENALTY: 0.0,
        INFO_REWARD_ACTION_MAG_PENALTY: 0.0,
        INFO_REWARD_ACTION_DELTA_PENALTY: 0.0,
    }


@dataclass
class CsoDeltaReward:
    """Stateful CSO-delta penalty based on cumulative node flooding volume."""

    node_ids: Sequence[str]
    scale: float = 1000.0
    _previous_cso_volume: float = field(default=0.0, init=False, repr=False)

    def __call__(self, payload: dict) -> tuple[float, dict]:
        step = int(payload.get("step", 0) or 0)
        nodes = payload["nodes"]
        cso_volume = 0.0
        for node_id in self.node_ids:
            cso_volume += float(nodes[node_id].statistics["flooding_volume"])

        if step <= 1:
            self._previous_cso_volume = 0.0
        delta = max(0.0, cso_volume - self._previous_cso_volume)
        self._previous_cso_volume = cso_volume

        reward_task = -delta / float(self.scale)
        return reward_task, {
            INFO_REWARD_TASK: reward_task,
            INFO_PEN_ACTION_MAG: 0.0,
            INFO_PEN_ACTION_DELTA: 0.0,
            **_zero_action_reward_penalties(),
            "cso_volume": cso_volume,
            "cso_volume_delta": delta,
        }


@dataclass
class CsoDeltaRewardWithActionPenalty:
    """Stateful CSO-delta reward plus action regularization."""

    node_ids: Sequence[str]
    scale: float = 1000.0
    action_delta_weight: float = 0.0
    action_magnitude_weight: float = 0.0
    _base_reward: CsoDeltaReward = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._base_reward = CsoDeltaReward(self.node_ids, scale=self.scale)

    def __call__(self, payload: dict) -> tuple[float, dict]:
        reward_task, extras = self._base_reward(payload)
        action = payload.get("action")
        prev_action = payload.get("prev_action")
        pen_action_mag = 0.0
        pen_action_delta = 0.0
        if action is not None:
            pen_action_mag = float(sum(abs(float(a)) for a in action))
        if action is not None and prev_action is not None:
            pen_action_delta = float(
                sum(abs(float(a) - float(b)) for a, b in zip(action, prev_action))
            )
        reward_action_mag_penalty = -float(self.action_magnitude_weight) * pen_action_mag
        reward_action_delta_penalty = -float(self.action_delta_weight) * pen_action_delta
        reward_action_penalty = reward_action_mag_penalty + reward_action_delta_penalty
        reward_total = float(reward_task) + reward_action_penalty
        extras = dict(extras or {})
        extras.update(
            {
                INFO_REWARD_TASK: float(reward_task),
                INFO_PEN_ACTION_MAG: pen_action_mag,
                INFO_PEN_ACTION_DELTA: pen_action_delta,
                INFO_REWARD_ACTION_PENALTY: reward_action_penalty,
                INFO_REWARD_ACTION_MAG_PENALTY: reward_action_mag_penalty,
                INFO_REWARD_ACTION_DELTA_PENALTY: reward_action_delta_penalty,
            }
        )
        return reward_total, extras


@dataclass
class FloodAndCsoDeltaRewardWithActionPenalty:
    """Delta-based CSO and non-CSO flood reward plus action regularization."""

    node_ids: Sequence[str]
    scale: float = 1000.0
    cso_weight: float = 1.0
    flood_weight: float = 2.0
    action_delta_weight: float = 0.0
    action_magnitude_weight: float = 0.0
    _previous_cso_volume: float = field(default=0.0, init=False, repr=False)
    _previous_non_cso_flood_volume: float = field(default=0.0, init=False, repr=False)

    def __call__(self, payload: dict) -> tuple[float, dict]:
        step = int(payload.get("step", 0) or 0)
        nodes = payload["nodes"]
        total_flood_vol = float(payload.get("total_flood_vol", 0.0) or 0.0)
        payload_cso_node_ids = tuple(str(item) for item in payload.get("cso_node_ids", ()) if item)
        use_payload_cso_metrics = bool(payload_cso_node_ids)

        cso_volume = payload.get("cso_volume")
        if cso_volume is None or not use_payload_cso_metrics:
            cso_volume = payload.get("cso_flood_vol")
        if cso_volume is None or not use_payload_cso_metrics:
            cso_volume = 0.0
            for node_id in self.node_ids:
                cso_volume += float(nodes[node_id].statistics["flooding_volume"])
        cso_volume = float(cso_volume)

        non_cso_flood_volume = payload.get("non_cso_flood_volume")
        if non_cso_flood_volume is None:
            non_cso_flood_volume = payload.get("non_cso_flood_vol")
        if non_cso_flood_volume is None:
            non_cso_flood_volume = 0.0
            for node_id, node in nodes.items():
                if node_id in self.node_ids:
                    continue
                non_cso_flood_volume += float(node.statistics["flooding_volume"])
        non_cso_flood_volume = float(non_cso_flood_volume)

        if step <= 1:
            self._previous_cso_volume = 0.0
            self._previous_non_cso_flood_volume = 0.0
        cso_delta = max(0.0, cso_volume - self._previous_cso_volume)
        non_cso_flood_delta = max(
            0.0,
            non_cso_flood_volume - self._previous_non_cso_flood_volume,
        )
        self._previous_cso_volume = cso_volume
        self._previous_non_cso_flood_volume = non_cso_flood_volume

        reward_task = -(
            (float(self.cso_weight) * cso_delta)
            + (float(self.flood_weight) * non_cso_flood_delta)
        ) / float(self.scale)

        action = payload.get("action")
        prev_action = payload.get("prev_action")
        pen_action_mag = 0.0
        pen_action_delta = 0.0
        if action is not None:
            pen_action_mag = float(sum(abs(float(a)) for a in action))
        if action is not None and prev_action is not None:
            pen_action_delta = float(
                sum(abs(float(a) - float(b)) for a, b in zip(action, prev_action))
            )
        reward_action_mag_penalty = -float(self.action_magnitude_weight) * pen_action_mag
        reward_action_delta_penalty = -float(self.action_delta_weight) * pen_action_delta
        reward_action_penalty = reward_action_mag_penalty + reward_action_delta_penalty
        reward_total = float(reward_task) + reward_action_penalty
        extras = {
            INFO_REWARD_TASK: float(reward_task),
            INFO_PEN_ACTION_MAG: pen_action_mag,
            INFO_PEN_ACTION_DELTA: pen_action_delta,
            INFO_REWARD_ACTION_PENALTY: reward_action_penalty,
            INFO_REWARD_ACTION_MAG_PENALTY: reward_action_mag_penalty,
            INFO_REWARD_ACTION_DELTA_PENALTY: reward_action_delta_penalty,
            "cso_volume": cso_volume,
            "cso_volume_delta": cso_delta,
            "cso_flood_vol": cso_volume,
            "delta_cso_flood_vol": cso_delta,
            "non_cso_flood_volume": non_cso_flood_volume,
            "non_cso_flood_volume_delta": non_cso_flood_delta,
            "non_cso_flood_vol": non_cso_flood_volume,
            "delta_non_cso_flood_vol": non_cso_flood_delta,
        }
        return reward_total, extras


def make_flood_penalty(
    cso_node_ids: Iterable[str],
    weight: float = 1.0,
) -> Callable[[dict], tuple[float, dict]]:
    """Penalize actual flood volume = total flood volume - CSO volume."""
    cso_node_ids = list(cso_node_ids)

    def _reward(payload: dict) -> tuple[float, dict]:
        nodes = payload["nodes"]
        total_flood = payload.get("total_flood_vol", 0.0)
        cso_flood = 0.0
        for node_id in cso_node_ids:
            cso_flood += nodes[node_id].statistics["flooding_volume"]
        flood_volume = max(0.0, total_flood - cso_flood)
        reward_task = -weight * flood_volume
        extras = {
            INFO_REWARD_TASK: reward_task,
            INFO_PEN_ACTION_MAG: 0.0,
            INFO_PEN_ACTION_DELTA: 0.0,
            **_zero_action_reward_penalties(),
        }
        return reward_task, extras

    return _reward


def make_cso_penalty(
    cso_node_ids: Iterable[str],
    weight: float = 1.0,
    scale: float = 1000.0,
) -> Callable[[dict], tuple[float, dict]]:
    """Create a reward function that penalizes CSO volume."""
    cso_node_ids = list(cso_node_ids)

    def _reward(payload: dict) -> tuple[float, dict]:
        nodes = payload["nodes"]
        payload_cso_node_ids = tuple(str(item) for item in payload.get("cso_node_ids", ()) if item)
        if "delta_cso_flood_vol" in payload and payload_cso_node_ids:
            cso_delta = payload.get("delta_cso_flood_vol", 0.0)
            reward_task = -weight * max(0.0, cso_delta) / scale
            return reward_task, {
                INFO_REWARD_TASK: reward_task,
                INFO_PEN_ACTION_MAG: 0.0,
                INFO_PEN_ACTION_DELTA: 0.0,
                **_zero_action_reward_penalties(),
            }
        if "delta_total_flood_vol" in payload:
            total_delta = payload.get("delta_total_flood_vol", 0.0)
            reward_task = -weight * max(0.0, total_delta) / scale
            return reward_task, {
                INFO_REWARD_TASK: reward_task,
                INFO_PEN_ACTION_MAG: 0.0,
                INFO_PEN_ACTION_DELTA: 0.0,
                **_zero_action_reward_penalties(),
            }
        cso_volume = 0.0
        for node_id in cso_node_ids:
            cso_volume += nodes[node_id].statistics["flooding_volume"]
        reward_task = -weight * max(0.0, cso_volume) / scale
        return reward_task, {
            INFO_REWARD_TASK: reward_task,
            INFO_PEN_ACTION_MAG: 0.0,
            INFO_PEN_ACTION_DELTA: 0.0,
            **_zero_action_reward_penalties(),
        }

    return _reward


def make_cso_penalty_with_action(
    cso_node_ids: Iterable[str],
    weight: float = 1.0,
    scale: float = 1000.0,
    action_mag_weight: float = 0.0,
    action_delta_weight: float = 0.0,
) -> Callable[[dict], tuple[float, dict]]:
    """CSO penalty plus action magnitude and action delta penalties."""
    cso_reward = make_cso_penalty(cso_node_ids, weight=weight, scale=scale)

    def _reward(payload: dict) -> tuple[float, dict]:
        reward_task, _ = cso_reward(payload)
        action = payload.get("action")
        prev_action = payload.get("prev_action")
        pen_action_mag = 0.0
        pen_action_delta = 0.0
        if action is not None:
            pen_action_mag = float(sum(abs(a) for a in action))
        if action is not None and prev_action is not None:
            pen_action_delta = float(sum(abs(a - b) for a, b in zip(action, prev_action)))
        reward_action_mag_penalty = -action_mag_weight * pen_action_mag
        reward_action_delta_penalty = -action_delta_weight * pen_action_delta
        reward_action_penalty = reward_action_mag_penalty + reward_action_delta_penalty
        reward = reward_task + reward_action_penalty
        extras = {
            INFO_REWARD_TASK: reward_task,
            INFO_PEN_ACTION_MAG: pen_action_mag,
            INFO_PEN_ACTION_DELTA: pen_action_delta,
            INFO_REWARD_ACTION_PENALTY: reward_action_penalty,
            INFO_REWARD_ACTION_MAG_PENALTY: reward_action_mag_penalty,
            INFO_REWARD_ACTION_DELTA_PENALTY: reward_action_delta_penalty,
        }
        return reward, extras

    return _reward
