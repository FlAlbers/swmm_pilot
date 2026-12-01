"""Public reward builders for named composed-signal objectives."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

def _metric_weight_key_name(key: Any) -> str:
    """Normalize one reward weight key to a configured signal name."""
    name = getattr(key, "name", None)
    if isinstance(name, str) and name.strip():
        return name
    return str(key)


def _normalize_metric_weights(
    weights: Mapping[Any, Any] | None,
    named_weights: Mapping[str, Any],
) -> dict[str, float]:
    """Return one normalized metric-name -> weight mapping."""
    normalized: dict[str, float] = {}

    def _add(name: str, value: Any) -> None:
        metric_name = str(name).strip()
        if not metric_name:
            raise ValueError("Reward metric names must be non-empty.")
        if metric_name in normalized:
            raise ValueError(f"Duplicate reward weight for metric {metric_name!r}.")
        normalized[metric_name] = float(value)

    for key, value in dict(weights or {}).items():
        _add(_metric_weight_key_name(key), value)
    for key, value in dict(named_weights).items():
        _add(str(key), value)
    return normalized


@dataclass(frozen=True)
class WeightedStepPenaltySpec:
    """Describe a reward that penalizes weighted step-local named values."""

    weights: Mapping[str, float]
    scale: float = 1.0
    action_delta_weight: float = 0.0
    clip_min: float | None = None
    clip_max: float | None = None
    name: str = "weighted_step_penalty"

    def __post_init__(self) -> None:
        if not self.weights:
            raise ValueError("Reward needs at least one metric weight")
        if self.scale <= 0:
            raise ValueError("Reward scale must be > 0")
        if self.action_delta_weight < 0:
            raise ValueError("action_delta_weight must be >= 0")


def weighted_step_penalty(
    weights: Mapping[Any, Any] | None = None,
    *,
    scale: float = 1.0,
    action_delta_weight: float = 0.0,
    clip_min: float | None = None,
    clip_max: float | None = None,
    **named_weights: float,
) -> WeightedStepPenaltySpec:
    """Return a named-signal step-penalty reward specification."""
    return WeightedStepPenaltySpec(
        weights=_normalize_metric_weights(weights, named_weights),
        scale=float(scale),
        action_delta_weight=float(action_delta_weight),
        clip_min=clip_min,
        clip_max=clip_max,
    )


class _RewardBuilder:
    """Namespace-style builder exposed as ``swmm_pilot.reward``."""

    def weighted_step_penalty(self, *args: Any, **kwargs: Any) -> WeightedStepPenaltySpec:
        return weighted_step_penalty(*args, **kwargs)


#: Reward builder: ``reward.weighted_step_penalty(...)``. Exposed as ``swmm_pilot.reward``.
reward = _RewardBuilder()


__all__ = [
    "WeightedStepPenaltySpec",
    "reward",
    "weighted_step_penalty",
]
