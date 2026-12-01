from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
from swmm_pilot.env.support.metrics import MetricRuntime
from swmm_pilot.env.support.rewards import WeightedStepPenaltyRuntime
from swmm_pilot import signal
from swmm_pilot.signal_builder import ComposedSignalSpec, MetricExposureSpec
from swmm_pilot.reward_builder import weighted_step_penalty


@dataclass
class _FakeSignal:
    key: str

    @property
    def ref(self) -> SimpleNamespace:
        return SimpleNamespace(ref=self.key)

    def read(self, env) -> float:
        return float(env[self.key])


def test_rate_metric_integrates_one_source() -> None:
    spec = ComposedSignalSpec(
        name="cso_volume",
        sources=("link.OF1.flow",),
        input_temporal="rate",
        time_transform="integral",
        aggregation="sum",
        negative_handling="allow",
    )
    runtime = MetricRuntime(
        spec=spec,
        compiled_sources=(_FakeSignal("a"),),
    )

    runtime.reset({"a": 2.0})

    assert runtime.step({"a": 2.0}, 10.0) == 20.0
    assert runtime.episode_value == 20.0


def test_rate_metric_integrates_multiple_sources() -> None:
    spec = ComposedSignalSpec(
        name="cso_volume",
        sources=("a", "b"),
        input_temporal="rate",
        time_transform="integral",
        aggregation="sum",
        negative_handling="allow",
    )
    runtime = MetricRuntime(
        spec=spec,
        compiled_sources=(_FakeSignal("a"), _FakeSignal("b")),
    )

    runtime.reset({"a": 2.0, "b": 3.0})

    assert runtime.step({"a": 2.0, "b": 3.0}, 10.0) == 50.0


def test_negative_rate_clamps_to_zero_when_requested() -> None:
    spec = ComposedSignalSpec(
        name="cso_volume",
        sources=("a",),
        input_temporal="rate",
        time_transform="integral",
        aggregation="sum",
        negative_handling="clamp_zero",
    )
    runtime = MetricRuntime(
        spec=spec,
        compiled_sources=(_FakeSignal("a"),),
    )

    runtime.reset({"a": -2.0})

    assert runtime.step({"a": -2.0}, 10.0) == 0.0


def test_cumulative_metric_uses_delta_from_previous_value() -> None:
    spec = ComposedSignalSpec(
        name="flood_volume",
        sources=("a",),
        input_temporal="cumulative",
        time_transform="delta",
        aggregation="sum",
        negative_handling="allow",
    )
    runtime = MetricRuntime(
        spec=spec,
        compiled_sources=(_FakeSignal("a"),),
    )

    runtime.reset({"a": 100.0})

    assert runtime.step({"a": 125.0}, 1.0) == 25.0
    assert runtime.episode_value == 25.0


def test_negative_cumulative_delta_clamps_to_zero() -> None:
    spec = ComposedSignalSpec(
        name="flood_volume",
        sources=("a",),
        input_temporal="cumulative",
        time_transform="delta",
        aggregation="sum",
        negative_handling="clamp_zero",
    )
    runtime = MetricRuntime(
        spec=spec,
        compiled_sources=(_FakeSignal("a"),),
    )

    runtime.reset({"a": 100.0})

    assert runtime.step({"a": 90.0}, 1.0) == 0.0


def test_instantaneous_metric_uses_current_aggregation() -> None:
    spec = ComposedSignalSpec(
        name="peak_depth",
        sources=("a", "b"),
        input_temporal="instantaneous",
        time_transform="current",
        aggregation="max",
        negative_handling="allow",
    )
    runtime = MetricRuntime(
        spec=spec,
        compiled_sources=(_FakeSignal("a"), _FakeSignal("b")),
    )

    runtime.reset({"a": 1.5, "b": 2.2})

    assert runtime.step({"a": 1.5, "b": 2.2}, 10.0) == 2.2
    assert runtime.episode_value == 2.2


def test_metric_rejects_invalid_temporal_combo() -> None:
    with pytest.raises(ValueError, match="Unsupported composed signal temporal combination"):
        ComposedSignalSpec(
            name="bad_metric",
            sources=("a",),
            input_temporal="instantaneous",
            time_transform="delta",
        )


def test_composed_signal_as_metric_builds_separate_metric_wrapper() -> None:
    metric = ComposedSignalSpec(
        name="cso_volume",
        sources=("a",),
        input_temporal="rate",
        time_transform="integral",
    ).track_as_metric(
        episode_aggregation="sum",
    )

    assert metric.signal == ComposedSignalSpec(
        name="cso_volume",
        sources=("a",),
        input_temporal="rate",
        time_transform="integral",
    )
    assert metric.exposure == MetricExposureSpec(
        episode_aggregation="sum",
    )


def test_raw_signal_track_as_metric_wraps_one_signal() -> None:
    metric = signal.node("J1").depth.track_as_metric(
        "j1_depth",
        episode_aggregation="max",
    )

    assert metric.name == "j1_depth"
    assert metric.signal.sources == ("node.J1.depth",)
    assert metric.signal.input_temporal == "instantaneous"
    assert metric.signal.time_transform == "current"
    assert metric.exposure == MetricExposureSpec(
        episode_aggregation="max",
    )


def test_weighted_step_penalty_reward_is_negative_weighted_sum() -> None:
    runtime = WeightedStepPenaltyRuntime(
        weighted_step_penalty(cso_volume=1.0, flood_volume=2.0, scale=10.0)
    )
    reward, extras = runtime.step({"cso_volume": 5.0, "flood_volume": 1.0})

    assert reward == -0.7
    assert extras["reward_task"] == -0.7


def test_reward_scale_is_applied() -> None:
    runtime = WeightedStepPenaltyRuntime(
        weighted_step_penalty(cso_volume=2.0, scale=20.0)
    )
    reward, _extras = runtime.step({"cso_volume": 5.0})

    assert reward == -0.5


def test_reward_accepts_metric_objects_as_weight_keys() -> None:
    flood_metric = ComposedSignalSpec(
        name="flood_volume",
        sources=("node.J1.flooding_volume",),
        input_temporal="cumulative",
        time_transform="delta",
    )
    runtime = WeightedStepPenaltyRuntime(
        weighted_step_penalty(weights={flood_metric: 2.0}, scale=20.0)
    )
    reward, _extras = runtime.step({"flood_volume": 5.0})

    assert reward == -0.5


def test_action_delta_penalty_is_applied() -> None:
    runtime = WeightedStepPenaltyRuntime(
        weighted_step_penalty(cso_volume=1.0, scale=10.0, action_delta_weight=2.0)
    )
    reward_1, extras_1 = runtime.step({"cso_volume": 5.0}, action=[0.0, 1.0])
    reward_2, extras_2 = runtime.step({"cso_volume": 5.0}, action=[1.0, 1.0])

    assert reward_1 == -0.5
    assert extras_1["pen_action_delta"] == 0.0
    assert reward_2 == -0.7
    assert extras_2["pen_action_delta"] == 1.0


def test_unknown_reward_metric_raises_key_error() -> None:
    runtime = WeightedStepPenaltyRuntime(weighted_step_penalty(cso_volume=1.0))

    with pytest.raises(KeyError, match="unknown metric"):
        runtime.step({"flood_volume": 1.0})
