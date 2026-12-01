"""Typed signal-reference, composed-signal, and metric-promotion builders."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Sequence, TypeAlias

from swmm_pilot.env.observation_transforms import NormalizedSignalSpec
from swmm_pilot.env.signal_registry import normalize_signal_refs


@dataclass(frozen=True)
class _SignalExpr:
    value: str

    def __str__(self) -> str:
        return self.value

    def normalized(
        self,
        *,
        scale: float,
        center: float = 0.0,
        clip: tuple[float | None, float | None] | None = None,
        label: str | None = None,
    ) -> NormalizedSignalSpec:
        """Return this raw signal with an explicit affine observation transform."""
        return NormalizedSignalSpec(
            source=self.value,
            scale=scale,
            center=center,
            clip=clip,
            label=label,
        )

    def track_as_metric(
        self,
        name: str,
        *,
        input_temporal: InputTemporal = "instantaneous",
        time_transform: TimeTransform = "current",
        aggregation: AggregationOp = "sum",
        negative_handling: NegativeHandling = "allow",
        unit: str | None = None,
        description: str | None = None,
        tags: Sequence[str] = (),
        episode_aggregation: EpisodeAggregation = "sum",
    ) -> "MetricSpec":
        """Promote one raw signal into a tracked metric via a composed wrapper."""
        return compose(
            name=name,
            signals=(self,),
            input_temporal=input_temporal,
            time_transform=time_transform,
            aggregation=aggregation,
            negative_handling=negative_handling,
            unit=unit,
            description=description,
            tags=tags,
        ).track_as_metric(episode_aggregation=episode_aggregation)


@dataclass(frozen=True)
class _NodeSignals:
    node_id: str

    @property
    def depth(self) -> _SignalExpr:
        return _SignalExpr(f"node.{self.node_id}.depth")

    @property
    def head(self) -> _SignalExpr:
        return _SignalExpr(f"node.{self.node_id}.head")

    @property
    def flooding(self) -> _SignalExpr:
        return _SignalExpr(f"node.{self.node_id}.flooding")

    @property
    def flooding_volume(self) -> _SignalExpr:
        return _SignalExpr(f"node.{self.node_id}.flooding_volume")

    @property
    def total_inflow(self) -> _SignalExpr:
        return _SignalExpr(f"node.{self.node_id}.total_inflow")

    @property
    def total_outflow(self) -> _SignalExpr:
        return _SignalExpr(f"node.{self.node_id}.total_outflow")

    @property
    def volume(self) -> _SignalExpr:
        return _SignalExpr(f"node.{self.node_id}.volume")

    def pollut_quality(self, pollutant: str) -> _SignalExpr:
        return _SignalExpr(f"node.{self.node_id}.pollut_quality.{pollutant}")

    def inflow_quality(self, pollutant: str) -> _SignalExpr:
        return _SignalExpr(f"node.{self.node_id}.inflow_quality.{pollutant}")

    def reactor_quality(self, pollutant: str) -> _SignalExpr:
        return _SignalExpr(f"node.{self.node_id}.reactor_quality.{pollutant}")


@dataclass(frozen=True)
class _LinkSignals:
    link_id: str

    @property
    def flow(self) -> _SignalExpr:
        return _SignalExpr(f"link.{self.link_id}.flow")

    @property
    def depth(self) -> _SignalExpr:
        return _SignalExpr(f"link.{self.link_id}.depth")

    @property
    def volume(self) -> _SignalExpr:
        return _SignalExpr(f"link.{self.link_id}.volume")

    @property
    def froude(self) -> _SignalExpr:
        return _SignalExpr(f"link.{self.link_id}.froude")

    @property
    def current_setting(self) -> _SignalExpr:
        return _SignalExpr(f"link.{self.link_id}.current_setting")

    @property
    def target_setting(self) -> _SignalExpr:
        return _SignalExpr(f"link.{self.link_id}.target_setting")

    def pollut_quality(self, pollutant: str) -> _SignalExpr:
        return _SignalExpr(f"link.{self.link_id}.pollut_quality.{pollutant}")

    def total_loading(self, pollutant: str) -> _SignalExpr:
        return _SignalExpr(f"link.{self.link_id}.total_loading.{pollutant}")

    def pollut_rate(self, pollutant: str) -> _SignalExpr:
        return _SignalExpr(f"link.{self.link_id}.pollut_rate.{pollutant}")

    def reactor_quality(self, pollutant: str) -> _SignalExpr:
        return _SignalExpr(f"link.{self.link_id}.reactor_quality.{pollutant}")

    @property
    def pump_flow(self) -> _SignalExpr:
        return _SignalExpr(f"link.{self.link_id}.pump_flow")

    @property
    def pump_current_setting(self) -> _SignalExpr:
        return _SignalExpr(f"link.{self.link_id}.pump_current_setting")

    @property
    def pump_target_setting(self) -> _SignalExpr:
        return _SignalExpr(f"link.{self.link_id}.pump_target_setting")

    @property
    def pump_head_gain(self) -> _SignalExpr:
        return _SignalExpr(f"link.{self.link_id}.pump_head_gain")

    @property
    def pump_hydraulic_power(self) -> _SignalExpr:
        return _SignalExpr(f"link.{self.link_id}.pump_hydraulic_power")


@dataclass(frozen=True)
class _RainGageSignals:
    gage_id: str

    @property
    def rainfall(self) -> _SignalExpr:
        return _SignalExpr(f"raingage.{self.gage_id}.rainfall")

    def rainfall_past(self, window_min: int) -> _SignalExpr:
        return _SignalExpr(f"raingage.{self.gage_id}.rainfall_past_{int(window_min)}min")


class _SystemSignals:
    @property
    def rainfall(self) -> _SignalExpr:
        return _SignalExpr("system.rainfall")

    @property
    def rainfall_cumulative(self) -> _SignalExpr:
        return _SignalExpr("system.rainfall_cumulative")

    def rainfall_past(self, window_min: int) -> _SignalExpr:
        return _SignalExpr(f"system.rainfall_past_{int(window_min)}min")

    def rainfall_forecast(self, window_min: int) -> _SignalExpr:
        return _SignalExpr(f"system.rainfall_forecast_{int(window_min)}min")

    @property
    def runoff(self) -> _SignalExpr:
        return _SignalExpr("system.runoff_stats.runoff")

    @property
    def evaporation(self) -> _SignalExpr:
        return _SignalExpr("system.runoff_stats.evaporation")

    @property
    def infiltration(self) -> _SignalExpr:
        return _SignalExpr("system.runoff_stats.infiltration")

    @property
    def flood_vol_total(self) -> _SignalExpr:
        return _SignalExpr("system.routing_stats.flooding")

    @property
    def flood_rate_total(self) -> _SignalExpr:
        return _SignalExpr("system.routing_stats.flood_rate")

    @property
    def time_sin(self) -> _SignalExpr:
        return _SignalExpr("system.time_sin")

    @property
    def time_cos(self) -> _SignalExpr:
        return _SignalExpr("system.time_cos")

    @property
    def episode_elapsed_fraction(self) -> _SignalExpr:
        return _SignalExpr("system.episode_elapsed_fraction")

    def routing_stats(self, key: str) -> _SignalExpr:
        return _SignalExpr(f"system.routing_stats.{key}")

    def runoff_stats(self, key: str) -> _SignalExpr:
        return _SignalExpr(f"system.runoff_stats.{key}")


InputTemporal = Literal["instantaneous", "rate", "cumulative"]
TimeTransform = Literal["current", "integral", "delta"]
AggregationOp = Literal["sum", "mean", "max", "min"]
NegativeHandling = Literal["allow", "clamp_zero", "abs"]
EpisodeAggregation = Literal["last", "sum", "max"]

_VALID_TEMPORAL_TRANSFORMS: set[tuple[InputTemporal, TimeTransform]] = {
    ("instantaneous", "current"),
    ("rate", "current"),
    ("rate", "integral"),
    ("cumulative", "current"),
    ("cumulative", "delta"),
}


@dataclass(frozen=True)
class MetricExposureSpec:
    """Describe how one promoted metric should be reduced per episode."""

    episode_aggregation: EpisodeAggregation = "sum"

    def __post_init__(self) -> None:
        if self.episode_aggregation not in {"last", "sum", "max"}:
            raise ValueError(
                "MetricExposureSpec.episode_aggregation must be one of "
                "'last', 'sum', or 'max'."
            )


@dataclass(frozen=True)
class ComposedSignalSpec:
    """Describe one named value composed from one or more raw signals."""

    name: str
    sources: tuple[str, ...]
    input_temporal: InputTemporal
    time_transform: TimeTransform
    aggregation: AggregationOp = "sum"
    negative_handling: NegativeHandling = "allow"
    unit: str | None = None
    description: str | None = None
    tags: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("ComposedSignalSpec.name must not be empty")
        if not self.sources:
            raise ValueError(f"ComposedSignalSpec {self.name!r} needs at least one source")
        if (self.input_temporal, self.time_transform) not in _VALID_TEMPORAL_TRANSFORMS:
            raise ValueError(
                "Unsupported composed signal temporal combination for "
                f"{self.name!r}: input_temporal={self.input_temporal!r}, "
                f"time_transform={self.time_transform!r}"
            )

    def track_as_metric(
        self,
        *,
        episode_aggregation: EpisodeAggregation = "sum",
    ) -> "MetricSpec":
        """Promote this composed signal into one tracked metric."""
        return MetricSpec(
            signal=self,
            exposure=MetricExposureSpec(episode_aggregation=episode_aggregation),
        )


@dataclass(frozen=True)
class MetricSpec:
    """One promoted metric built from a composed signal plus exposure rules."""

    signal: ComposedSignalSpec
    exposure: MetricExposureSpec = field(default_factory=MetricExposureSpec)

    @property
    def name(self) -> str:
        return self.signal.name

    @property
    def sources(self) -> tuple[str, ...]:
        return self.signal.sources

    def with_exposure(self, **kwargs: Any) -> "MetricSpec":
        """Return a copy with updated exposure settings."""
        allowed_keys = {"episode_aggregation"}
        unknown_keys = sorted(set(kwargs) - allowed_keys)
        if unknown_keys:
            raise TypeError(
                "Unknown metric exposure fields: "
                f"{unknown_keys}"
            )
        return MetricSpec(
            signal=self.signal,
            exposure=MetricExposureSpec(
                episode_aggregation=kwargs.get(
                    "episode_aggregation",
                    self.exposure.episode_aggregation,
                ),
            ),
        )

SignalDefinition: TypeAlias = ComposedSignalSpec | MetricSpec


def as_composed_signal(spec: SignalDefinition) -> ComposedSignalSpec:
    """Return the composed-signal definition behind one configured signal entry."""
    if isinstance(spec, MetricSpec):
        return spec.signal
    return spec


def as_metric_spec(spec: SignalDefinition) -> MetricSpec | None:
    """Return one promoted metric wrapper, or None for plain composed signals."""
    if isinstance(spec, MetricSpec):
        return spec
    return None


def _normalized_sources(sources: Sequence[Any]) -> tuple[str, ...]:
    """Return validated canonical signal refs for one composed signal."""
    refs = normalize_signal_refs(sources)
    if not refs:
        raise ValueError("Composed signal sources must not be empty")
    return tuple(refs)


def compose(
    *,
    name: str,
    signals: Sequence[Any],
    input_temporal: InputTemporal,
    time_transform: TimeTransform,
    aggregation: AggregationOp = "sum",
    negative_handling: NegativeHandling = "allow",
    unit: str | None = None,
    description: str | None = None,
    tags: Sequence[str] = (),
) -> ComposedSignalSpec:
    """Return one named composed signal from explicit signal semantics."""
    return ComposedSignalSpec(
        name=name,
        sources=_normalized_sources(signals),
        input_temporal=input_temporal,
        time_transform=time_transform,
        aggregation=aggregation,
        negative_handling=negative_handling,
        unit=unit,
        description=description,
        tags=tuple(str(tag) for tag in tags),
    )

def track_as_metric(spec: Any, **kwargs: Any) -> MetricSpec:
    """Promote a raw signal, composed signal, or metric to a tracked metric."""
    return signal.track_as_metric(spec, **kwargs)


def volume_from_rate(
    name: str,
    sources: Sequence[Any],
    *,
    positive_only: bool = True,
    unit: str = "m3",
    description: str | None = None,
    tags: Sequence[str] = (),
) -> ComposedSignalSpec:
    """Return a step-local volume built by integrating rate signals."""
    return compose(
        name=name,
        signals=sources,
        input_temporal="rate",
        time_transform="integral",
        aggregation="sum",
        negative_handling="clamp_zero" if positive_only else "allow",
        unit=unit,
        description=description,
        tags=tags,
    )


def volume_from_cumulative(
    name: str,
    sources: Sequence[Any],
    *,
    unit: str = "m3",
    description: str | None = None,
    tags: Sequence[str] = (),
) -> ComposedSignalSpec:
    """Return a step-local volume built from cumulative source deltas."""
    return compose(
        name=name,
        signals=sources,
        input_temporal="cumulative",
        time_transform="delta",
        aggregation="sum",
        negative_handling="clamp_zero",
        unit=unit,
        description=description,
        tags=tags,
    )


def current_value(
    name: str,
    sources: Sequence[Any],
    *,
    aggregation: AggregationOp = "sum",
    unit: str | None = None,
    description: str | None = None,
    tags: Sequence[str] = (),
) -> ComposedSignalSpec:
    """Return a named current-value composed signal."""
    return compose(
        name=name,
        signals=sources,
        input_temporal="instantaneous",
        time_transform="current",
        aggregation=aggregation,
        negative_handling="allow",
        unit=unit,
        description=description,
        tags=tags,
    )


class _SignalBuilder:
    MetricExposureSpec = MetricExposureSpec
    ComposedSignalSpec = ComposedSignalSpec
    MetricSpec = MetricSpec
    NormalizedSignalSpec = NormalizedSignalSpec

    def node(self, node_id: str) -> _NodeSignals:
        return _NodeSignals(node_id)

    def link(self, link_id: str) -> _LinkSignals:
        return _LinkSignals(link_id)

    def raingage(self, gage_id: str) -> _RainGageSignals:
        return _RainGageSignals(gage_id)

    def system(self) -> _SystemSignals:
        return _SystemSignals()

    def compose(self, **kwargs: Any) -> ComposedSignalSpec:
        return compose(**kwargs)

    def track_as_metric(self, spec: Any, **kwargs: Any) -> MetricSpec:
        if isinstance(spec, MetricSpec):
            return spec.with_exposure(**kwargs)
        if isinstance(spec, ComposedSignalSpec):
            return spec.track_as_metric(**kwargs)
        if isinstance(spec, _SignalExpr):
            return spec.track_as_metric(**kwargs)
        raise TypeError(
            "signal.track_as_metric(...) expects a raw signal, composed signal, "
            f"or metric, got {type(spec).__name__}."
        )

    def volume_from_rate(self, name: str, sources: Sequence[Any], **kwargs: Any) -> ComposedSignalSpec:
        return volume_from_rate(name, sources, **kwargs)

    def volume_from_cumulative(
        self,
        name: str,
        sources: Sequence[Any],
        **kwargs: Any,
    ) -> ComposedSignalSpec:
        return volume_from_cumulative(name, sources, **kwargs)

    def current_value(self, name: str, sources: Sequence[Any], **kwargs: Any) -> ComposedSignalSpec:
        return current_value(name, sources, **kwargs)


#: Signal builder: ``signal.node(id)``, ``signal.link(id)``, ``signal.raingage(id)``,
#: ``signal.system()`` and the metric helpers ``compose``, ``volume_from_rate``,
#: ``volume_from_cumulative``, ``current_value``. Exposed as ``swmm_pilot.signal``.
signal = _SignalBuilder()


__all__ = [
    "AggregationOp",
    "ComposedSignalSpec",
    "EpisodeAggregation",
    "InputTemporal",
    "MetricExposureSpec",
    "MetricSpec",
    "NegativeHandling",
    "NormalizedSignalSpec",
    "SignalDefinition",
    "TimeTransform",
    "as_composed_signal",
    "as_metric_spec",
    "compose",
    "current_value",
    "signal",
    "track_as_metric",
    "volume_from_cumulative",
    "volume_from_rate",
]
