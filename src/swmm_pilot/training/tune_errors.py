"""Shared Ray Tune error formatting helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable


def compact_trial_error(error: object) -> str:
    """Return the deepest useful trial-error summary from one exception chain."""
    current = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        next_error = getattr(current, "cause", None)
        if next_error is None:
            next_error = getattr(current, "__cause__", None)
        if next_error is None:
            next_error = getattr(current, "__context__", None)
        if next_error is None:
            break
        current = next_error
    error_type = type(current).__name__
    message = str(current).strip() or repr(current)
    return f"{error_type}: {message}"


def format_errored_trials(results: Iterable[object]) -> str:
    """Return one compact semicolon-separated summary of errored Tune trials."""
    formatted: list[str] = []
    for result in results:
        error = getattr(result, "error", None)
        if not error:
            continue
        trial_name = Path(str(getattr(result, "path", "trial"))).name
        formatted.append(f"{trial_name} [{compact_trial_error(error)}]")
    return "; ".join(formatted)


def raise_for_errored_trials(results: Iterable[object], *, run_label: str) -> None:
    """Raise one RuntimeError when any Tune trial failed."""
    formatted = format_errored_trials(results)
    if not formatted:
        return
    raise RuntimeError(f"{run_label} failed: {formatted}")


__all__ = [
    "compact_trial_error",
    "format_errored_trials",
    "raise_for_errored_trials",
]
