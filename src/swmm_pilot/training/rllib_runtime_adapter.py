"""Adapter registry for algorithm-specific RLlib runtime hooks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping


@dataclass(frozen=True)
class RllibRuntimeAdapter:
    """Algorithm-specific hooks consumed by generic RLlib Tune runtime."""

    runtime_adapter_key: str
    algorithm_label: str
    run_type: str
    validate_spec: Callable[..., None]
    build_algo: Callable[..., Any]
    build_resource_request: Callable[..., Any]
    curated_metric_keys: Callable[[Any], set[str]]
    build_param_space: Callable[[Any], Mapping[str, Any]]
    build_manifest_fields: Callable[[Any], Mapping[str, Any]]
    preview_printer: Callable[..., None]


def get_rllib_runtime_adapter(spec) -> RllibRuntimeAdapter:
    """Return runtime adapter for one compiled RLlib training spec."""
    runtime_adapter_key = getattr(spec, "runtime_adapter_key", None)
    if runtime_adapter_key is None:
        raise NotImplementedError(
            f"No RLlib runtime adapter key is available for {type(spec).__name__}."
        )
    return _adapter_registry()[str(runtime_adapter_key)]


def _adapter_registry() -> dict[str, RllibRuntimeAdapter]:
    from .rllib_algo_generic import RLLIB_RUNTIME_ADAPTER
    from .rllib_algo_ppo import PPO_RUNTIME_ADAPTER
    from .rllib_algo_sac import SAC_RUNTIME_ADAPTER

    return {
        RLLIB_RUNTIME_ADAPTER.runtime_adapter_key: RLLIB_RUNTIME_ADAPTER,
        PPO_RUNTIME_ADAPTER.runtime_adapter_key: PPO_RUNTIME_ADAPTER,
        SAC_RUNTIME_ADAPTER.runtime_adapter_key: SAC_RUNTIME_ADAPTER,
    }


def _compiler_registry() -> dict[str, Callable[..., Any]]:
    from .rllib_algo_generic import RllibTrainingSpec
    from .rllib_algo_ppo import PpoTrainingSpec
    from .rllib_algo_sac import SacTrainingSpec

    return {
        "rllib": RllibTrainingSpec.from_training_spec,
        "ppo": PpoTrainingSpec.from_training_spec,
        "sac": SacTrainingSpec.from_training_spec,
    }


def compile_rllib_training_spec(training_spec):
    """Compile one framework-facing training spec into one RLlib runtime spec."""
    algorithm_key = getattr(training_spec.algorithm, "algorithm_key", None)
    if not algorithm_key:
        raise NotImplementedError(
            "No RLlib training compiler is available because the algorithm spec "
            f"{type(training_spec.algorithm).__name__} does not define an algorithm_key."
        )
    compiler = _compiler_registry().get(str(algorithm_key))
    if compiler is not None:
        return compiler(training_spec)
    raise NotImplementedError(
        "No RLlib training compiler is available for algorithm_key="
        f"{algorithm_key!r} ({type(training_spec.algorithm).__name__})."
    )


def print_rllib_runtime_preview(runtime_spec, *, label: str, extra: Mapping[str, Any] | None = None) -> None:
    """Print preview for one compiled RLlib runtime spec through adapter registry."""
    adapter = get_rllib_runtime_adapter(runtime_spec)
    adapter.preview_printer(runtime_spec, label=label, extra=extra)


__all__ = [
    "compile_rllib_training_spec",
    "print_rllib_runtime_preview",
    "RllibRuntimeAdapter",
    "get_rllib_runtime_adapter",
]
