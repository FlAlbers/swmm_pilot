from __future__ import annotations

"""Unit tests for the shared episode-metric contract exposed to RLlib.

These tests protect the static metric registry that maps env info payloads onto
episode-level metrics for downstream logging and reporting.
"""

from swmm_pilot.env.env_contract import (
    DEFAULT_RLLIB_EPISODE_METRICS,
    INFO_FLOOD_RATE_TOTAL,
    INFO_FLOOD_VOL_DELTA,
    INFO_FLOOD_VOL_TOTAL,
    INFO_MAX_NODE_DEPTH,
    INFO_PEN_ACTION_DELTA,
    INFO_PEN_ACTION_MAG,
    INFO_REWARD_ACTION_DELTA_PENALTY,
    INFO_REWARD_ACTION_MAG_PENALTY,
    INFO_REWARD_ACTION_PENALTY,
    INFO_REWARD_TASK,
    EpisodeMetricSpec,
    build_metric_episode_metric_specs,
)
from swmm_pilot.signal_builder import ComposedSignalSpec


def test_episode_metric_specs_are_well_formed() -> None:
    # Validate the static metric registry itself: reducers must stay known and
    # metric keys must remain unique for downstream logging/reporting.
    assert DEFAULT_RLLIB_EPISODE_METRICS
    assert all(isinstance(spec, EpisodeMetricSpec) for spec in DEFAULT_RLLIB_EPISODE_METRICS)
    assert all(spec.reducer in {"last", "sum", "max"} for spec in DEFAULT_RLLIB_EPISODE_METRICS)
    assert len({spec.metric_key for spec in DEFAULT_RLLIB_EPISODE_METRICS}) == len(DEFAULT_RLLIB_EPISODE_METRICS)


def test_rllib_episode_metrics_cover_core_reward_and_flood_keys() -> None:
    # Guard the public training contract: default RLlib metrics now cover the
    # generic reward/control aggregates only. Domain flood/CSO metrics should
    # come from explicit metric exposure, not the legacy default registry.
    info_keys = {spec.info_key for spec in DEFAULT_RLLIB_EPISODE_METRICS}
    assert INFO_REWARD_TASK in info_keys
    assert INFO_FLOOD_VOL_TOTAL not in info_keys
    assert INFO_FLOOD_VOL_DELTA not in info_keys
    assert INFO_FLOOD_RATE_TOTAL not in info_keys
    assert INFO_MAX_NODE_DEPTH not in info_keys
    assert INFO_PEN_ACTION_MAG in info_keys
    assert INFO_PEN_ACTION_DELTA in info_keys
    assert INFO_REWARD_ACTION_PENALTY in info_keys
    assert INFO_REWARD_ACTION_MAG_PENALTY in info_keys
    assert INFO_REWARD_ACTION_DELTA_PENALTY in info_keys


def test_metric_exposure_builds_rllib_episode_specs() -> None:
    metrics = [
        ComposedSignalSpec(
            name="cso_volume",
            sources=("link.OF1.flow",),
            input_temporal="rate",
            time_transform="integral",
        ).track_as_metric(episode_aggregation="sum"),
        ComposedSignalSpec(
            name="depth_now",
            sources=("node.J1.depth",),
            input_temporal="instantaneous",
            time_transform="current",
        ),
    ]

    derived = build_metric_episode_metric_specs(metrics)

    assert derived == (
        EpisodeMetricSpec(
            info_key="metrics.cso_volume",
            metric_key="metric/cso_volume",
            reducer="sum",
            default=0.0,
        ),
    )
