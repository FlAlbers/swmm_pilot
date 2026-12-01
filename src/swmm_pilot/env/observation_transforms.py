"""Observation transform specifications for SWMM environment features."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class NormalizedSignalSpec:
    """One scalar signal plus an explicit affine normalization transform."""

    source: str
    scale: float
    center: float = 0.0
    clip: tuple[float | None, float | None] | None = None
    label: str | None = None

    def __post_init__(self) -> None:
        source = str(self.source).strip()
        if not source:
            raise ValueError("NormalizedSignalSpec.source must not be empty.")
        object.__setattr__(self, "source", source)
        scale = float(self.scale)
        center = float(self.center)
        if not math.isfinite(scale) or scale == 0.0:
            raise ValueError("NormalizedSignalSpec.scale must be a finite non-zero value.")
        if not math.isfinite(center):
            raise ValueError("NormalizedSignalSpec.center must be finite.")
        object.__setattr__(self, "scale", scale)
        object.__setattr__(self, "center", center)
        if self.clip is not None:
            low, high = self.clip
            low_value = None if low is None else float(low)
            high_value = None if high is None else float(high)
            if low_value is not None and not math.isfinite(low_value):
                raise ValueError("NormalizedSignalSpec.clip lower bound must be finite.")
            if high_value is not None and not math.isfinite(high_value):
                raise ValueError("NormalizedSignalSpec.clip upper bound must be finite.")
            if low_value is not None and high_value is not None and low_value > high_value:
                raise ValueError("NormalizedSignalSpec.clip lower bound must be <= upper bound.")
            object.__setattr__(self, "clip", (low_value, high_value))
        if self.label is not None and not str(self.label).strip():
            raise ValueError("NormalizedSignalSpec.label must not be empty.")

    def __str__(self) -> str:
        return self.label or f"{self.source}__norm"

    def apply(self, value: float) -> float:
        """Apply the configured affine transform and optional clipping."""
        normalized = (float(value) - self.center) / self.scale
        if self.clip is not None:
            low, high = self.clip
            if low is not None:
                normalized = max(low, normalized)
            if high is not None:
                normalized = min(high, normalized)
        return float(normalized)

    def as_dict(self) -> dict[str, Any]:
        """Return JSON-like metadata for tracking/reporting."""
        return {
            "source": self.source,
            "scale": self.scale,
            "center": self.center,
            "clip": None if self.clip is None else list(self.clip),
            "label": self.label,
            "feature_label": str(self),
            "transform": "affine",
        }


__all__ = ["NormalizedSignalSpec"]
