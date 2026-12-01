"""Shared env-info contract for logging and training integrations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

from swmm_pilot.signal_builder import SignalDefinition, as_metric_spec


INFO_SWMM_TIME = "swmm_time"
INFO_EVENT_ID = "event_id"
INFO_FLOOD_VOL_TOTAL = "flood_vol_total"
INFO_FLOOD_VOL_DELTA = "flood_vol_delta"
INFO_FLOOD_RATE_TOTAL = "flood_rate_total"
INFO_CSO_FLOOD_VOL = "cso_flood_vol"
INFO_CSO_FLOOD_VOL_DELTA = "cso_flood_vol_delta"
INFO_NON_CSO_FLOOD_VOL = "non_cso_flood_vol"
INFO_NON_CSO_FLOOD_VOL_DELTA = "non_cso_flood_vol_delta"
INFO_MAX_NODE_DEPTH = "max_node_depth"
INFO_MAX_NODE_DEPTH_ID = "max_node_depth_id"
INFO_REWARD_TASK = "reward_task"
INFO_PEN_ACTION_MAG = "pen_action_mag"
INFO_PEN_ACTION_DELTA = "pen_action_delta"
INFO_CONTROL_ACTION_CHANGE_COUNT = "control_action_change_count"
INFO_REWARD_ACTION_PENALTY = "reward_action_penalty"
INFO_REWARD_ACTION_MAG_PENALTY = "reward_action_mag_penalty"
INFO_REWARD_ACTION_DELTA_PENALTY = "reward_action_delta_penalty"


@dataclass(frozen=True)
class EpisodeMetricSpec:
    """Describe how one env info key should be aggregated across an episode."""

    info_key: str
    metric_key: str
    reducer: Literal["last", "sum", "max"]
    default: float | None = 0.0


DEFAULT_RLLIB_EPISODE_METRICS = (
    EpisodeMetricSpec(INFO_REWARD_TASK, "reward/task_sum", "sum", 0.0),
    EpisodeMetricSpec(INFO_PEN_ACTION_MAG, "control/action_magnitude_sum", "sum", 0.0),
    EpisodeMetricSpec(INFO_PEN_ACTION_DELTA, "control/action_change_sum", "sum", 0.0),
    EpisodeMetricSpec(INFO_CONTROL_ACTION_CHANGE_COUNT, "control/action_change_count", "sum", 0.0),
    EpisodeMetricSpec(INFO_REWARD_ACTION_PENALTY, "reward/action_penalty_sum", "sum", 0.0),
    EpisodeMetricSpec(INFO_REWARD_ACTION_MAG_PENALTY, "reward/action_magnitude_penalty_sum", "sum", 0.0),
    EpisodeMetricSpec(INFO_REWARD_ACTION_DELTA_PENALTY, "reward/action_change_penalty_sum", "sum", 0.0),
)


def default_rllib_episode_metrics() -> tuple[EpisodeMetricSpec, ...]:
    """Return the default episode metric aggregation specs for RLlib training."""
    return tuple(DEFAULT_RLLIB_EPISODE_METRICS)


def build_metric_episode_metric_specs(
    metrics: Sequence[SignalDefinition],
) -> tuple[EpisodeMetricSpec, ...]:
    """Return RLlib episode-metric specs derived from promoted metrics."""
    derived_specs: list[EpisodeMetricSpec] = []
    for configured_signal in metrics:
        metric = as_metric_spec(configured_signal)
        if metric is None:
            continue
        derived_specs.append(
            EpisodeMetricSpec(
                info_key=f"metrics.{metric.name}",
                metric_key=f"metric/{metric.name}",
                reducer=metric.exposure.episode_aggregation,
                default=0.0,
            )
        )
    return tuple(derived_specs)


def merge_episode_metric_specs(
    *groups: Sequence[EpisodeMetricSpec],
) -> tuple[EpisodeMetricSpec, ...]:
    """Merge episode metric specs while keeping the first definition per metric key."""
    merged: list[EpisodeMetricSpec] = []
    seen_metric_keys: set[str] = set()
    for group in groups:
        for spec in group:
            if spec.metric_key in seen_metric_keys:
                continue
            seen_metric_keys.add(spec.metric_key)
            merged.append(spec)
    return tuple(merged)
