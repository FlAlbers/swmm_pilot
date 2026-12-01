"""Internal helpers for evaluating configured composed signals."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import fsum
from typing import Any, Sequence

from swmm_pilot.env.signal_registry import CompiledSignal, SIGNAL_REGISTRY
from swmm_pilot.signal_builder import (
    ComposedSignalSpec,
    SignalDefinition,
    as_composed_signal,
)


def _aggregate(values: list[float], op: str) -> float:
    """Reduce metric contributions to one scalar."""
    if not values:
        return 0.0
    if op == "sum":
        return fsum(values)
    if op == "mean":
        return fsum(values) / len(values)
    if op == "max":
        return max(values)
    if op == "min":
        return min(values)
    raise ValueError(f"Unsupported aggregation op: {op!r}")


def _apply_negative_policy(value: float, policy: str) -> float:
    """Normalize sign handling for one metric contribution."""
    if policy == "allow":
        return value
    if policy == "clamp_zero":
        return max(value, 0.0)
    if policy == "abs":
        return abs(value)
    raise ValueError(f"Unsupported negative policy: {policy!r}")


@dataclass
class MetricRuntime:
    """Evaluate one named composed signal from compiled scalar signals."""

    spec: ComposedSignalSpec
    compiled_sources: tuple[CompiledSignal, ...]
    previous_values: dict[str, float] = field(default_factory=dict)
    episode_value: float = 0.0

    def reset(self, env: Any) -> None:
        """Reset episode totals and prime cumulative baselines."""
        self.episode_value = 0.0
        self.previous_values.clear()
        if self.spec.input_temporal == "cumulative":
            for signal in self.compiled_sources:
                self.previous_values[signal.ref.ref] = float(signal.read(env))

    def step(self, env: Any, dt_seconds: float) -> float:
        """Return the current step-local metric value."""
        if dt_seconds < 0:
            raise ValueError("dt_seconds must be >= 0")

        contributions: list[float] = []
        for signal in self.compiled_sources:
            current = float(signal.read(env))
            if self.spec.time_transform == "integral":
                contribution = current * dt_seconds
            elif self.spec.time_transform == "delta":
                previous = self.previous_values.get(signal.ref.ref, current)
                contribution = current - previous
                self.previous_values[signal.ref.ref] = current
            elif self.spec.time_transform == "current":
                contribution = current
                if self.spec.input_temporal == "cumulative":
                    self.previous_values[signal.ref.ref] = current
            else:
                raise ValueError(
                    f"Unsupported time_transform: {self.spec.time_transform!r}"
                )
            contributions.append(
                _apply_negative_policy(contribution, self.spec.negative_handling)
            )

        value = _aggregate(contributions, self.spec.aggregation)
        if self.spec.time_transform in {"integral", "delta"}:
            self.episode_value += value
        else:
            self.episode_value = value
        return value


@dataclass
class MetricManager:
    """Own all configured metrics for one env instance."""

    runtimes: dict[str, MetricRuntime]

    @property
    def metric_names(self) -> tuple[str, ...]:
        return tuple(self.runtimes.keys())

    def reset(self, env: Any) -> None:
        for runtime in self.runtimes.values():
            runtime.reset(env)

    def zero_metrics(self) -> dict[str, float]:
        return {name: 0.0 for name in self.runtimes}

    def step(self, env: Any, dt_seconds: float) -> dict[str, float]:
        return {
            name: runtime.step(env, dt_seconds)
            for name, runtime in self.runtimes.items()
        }

    def episode_totals(self) -> dict[str, float]:
        return {
            name: runtime.episode_value
            for name, runtime in self.runtimes.items()
        }


def compile_metric_manager(specs: Sequence[SignalDefinition]) -> MetricManager | None:
    """Compile configured composed signals into a runtime manager."""
    if not specs:
        return None

    runtimes: dict[str, MetricRuntime] = {}
    for configured_spec in specs:
        spec = as_composed_signal(configured_spec)
        if spec.name in runtimes:
            raise ValueError(f"Duplicate composed signal name: {spec.name!r}")
        compiled = tuple(SIGNAL_REGISTRY.compile_many(spec.sources))
        runtimes[spec.name] = MetricRuntime(spec=spec, compiled_sources=compiled)
    return MetricManager(runtimes=runtimes)


__all__ = [
    "MetricManager",
    "MetricRuntime",
    "compile_metric_manager",
]
