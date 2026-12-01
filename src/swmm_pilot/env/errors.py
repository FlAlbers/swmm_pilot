"""Custom environment exceptions for SWMM/PySWMM startup failures."""

from __future__ import annotations


class SwmmEnvRuntimeError(RuntimeError):
    """Base class for runtime failures while preparing or starting one episode."""

    def __init__(self, message: str, phase: str | None = None) -> None:
        super().__init__(message)
        self.phase = phase or "unknown"
        self.message = message

    def __str__(self) -> str:
        return self.message


class SwmmInputPreparationError(SwmmEnvRuntimeError):
    """Raised when swmm_pilot fails before SWMM itself starts."""


class SwmmSimulationStartError(SwmmEnvRuntimeError):
    """Raised when PySWMM/SWMM fails while opening or starting one simulation."""


__all__ = [
    "SwmmEnvRuntimeError",
    "SwmmInputPreparationError",
    "SwmmSimulationStartError",
]
