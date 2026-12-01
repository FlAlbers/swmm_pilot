"""Build RLlib training specs from orchestration run inputs."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path
from typing import Any, Mapping, Sequence

from swmm_pilot.training import (
    DistributedTopology,
    TrainingRunContext,
    TrainingRunSpec,
    resolve_partition_compatible_topology,
)
from swmm_pilot.training.rllib_algo_ppo import PpoTrainingSpec


_TRAINING_RUN_SPEC_KEYS = {
    "training_iterations",
    "train_batch_size_per_learner",
    "max_env_steps",
    "max_wall_time_s",
    "framework",
}
_RLIB_SPEC_KEYS = {
    field.name
    for field in fields(PpoTrainingSpec)
    if field.name not in {"run", "env_config", "evaluation_partition_event_configs"}
}
_TOPOLOGY_KEYS = {field.name for field in fields(DistributedTopology)}


def _mapping_value(values: Mapping[str, Any], key: str, default: Any = None) -> Any:
    """Read a backend config value without mutating the caller's mapping."""
    return values[key] if key in values else default


def _build_topology(backend_config: Mapping[str, Any]) -> DistributedTopology:
    """Build the training topology from backend config values."""
    raw_topology = _mapping_value(backend_config, "topology", {}) or {}
    if isinstance(raw_topology, DistributedTopology):
        topology_values = {key: getattr(raw_topology, key) for key in _TOPOLOGY_KEYS}
    else:
        topology_values = dict(raw_topology)
    for key in _TOPOLOGY_KEYS:
        if key in backend_config:
            topology_values[key] = backend_config[key]
    return DistributedTopology(**topology_values)


def _event_partition_count(
    backend_config: Mapping[str, Any],
    execution_units: Sequence[Any],
) -> int:
    """Return the compact event-partition count used for RLlib routing."""
    configured = _mapping_value(
        backend_config,
        "event_partitions",
        _mapping_value(backend_config, "num_event_partitions"),
    )
    if configured is not None:
        count = int(configured)
    else:
        count = len(execution_units) or 1
    if count < 1:
        raise ValueError("RLlib event partition count must be at least 1")
    if execution_units and count > len(execution_units):
        raise ValueError("RLlib event partition count cannot exceed execution unit count")
    return count


def _unit_event_config(unit: Any) -> dict[str, Any]:
    """Translate one execution unit into the event config consumed by RLlib envs."""
    metadata = dict(getattr(unit, "event_metadata", {}) or {})
    event_config = {
        "event_id": str(getattr(unit, "event_id")),
        "inp_path": str(getattr(unit, "resolved_input_file")),
    }
    if metadata.get("input_overrides"):
        event_config["input_overrides"] = metadata["input_overrides"]
    for source_key, target_key in (
        ("hotstart_path", "hotstart_path"),
        ("forecast_path", "forecast_path"),
        ("precip_forecast_path", "forecast_path"),
    ):
        if source_key in metadata and metadata[source_key] is not None:
            event_config[target_key] = str(metadata[source_key])
    return event_config


def _build_partition_event_configs(
    execution_units: Sequence[Any],
    *,
    num_partitions: int,
) -> dict[int, tuple[dict[str, Any], ...]]:
    """Assign selected execution units to compact RLlib event partitions."""
    buckets: list[list[dict[str, Any]]] = [[] for _ in range(num_partitions)]
    for index, unit in enumerate(execution_units):
        buckets[index % num_partitions].append(_unit_event_config(unit))
    return {
        partition_index: tuple(configs)
        for partition_index, configs in enumerate(buckets)
        if configs
    }


def _base_env_config(spec: Any, execution_units: Sequence[Any]) -> dict[str, Any]:
    """Build the base env config for RLlib workers."""
    env_config = dict(getattr(spec, "env_config", {}) or {})
    if "inp_path" not in env_config and execution_units:
        env_config["inp_path"] = str(getattr(execution_units[0], "resolved_input_file"))
    return env_config


def build_rllib_training_spec_from_run(
    *,
    spec: Any,
    run_id: str,
    scheduler_context: Any,
    execution_units: Sequence[Any],
) -> PpoTrainingSpec:
    """Build an RLlib PPO training spec from generic orchestration inputs."""
    backend_config = dict(
        getattr(
            spec,
            "resolved_backend_config",
            getattr(spec, "backend_config", {}),
        )
        or {}
    )
    output_root = Path(str(_mapping_value(backend_config, "output_root", Path("runs"))))
    num_event_partitions = _event_partition_count(backend_config, execution_units)
    partition_event_configs = _build_partition_event_configs(
        execution_units,
        num_partitions=num_event_partitions,
    )
    requested_topology = _build_topology(backend_config)
    topology = resolve_partition_compatible_topology(
        requested_topology,
        train_partition_count=num_event_partitions,
    )
    tracking_config = dict(getattr(spec, "tracking_config", {}) or {})

    training_kwargs = {
        key: backend_config[key]
        for key in _TRAINING_RUN_SPEC_KEYS
        if key in backend_config
    }
    rllib_kwargs = {
        key: backend_config[key]
        for key in _RLIB_SPEC_KEYS
        if key in backend_config
    }
    rllib_kwargs.setdefault("evaluation_interval", 0)

    training_run = TrainingRunSpec(
        context=TrainingRunContext(
            experiment_id=str(getattr(spec, "experiment_id")),
            run_id=str(run_id),
            output_root=output_root,
            partition_index=int(getattr(scheduler_context, "partition_index", 0)),
            num_partitions=num_event_partitions,
            scheduler_job_id=getattr(scheduler_context, "scheduler_job_id", None),
            scheduler_task_id=getattr(scheduler_context, "scheduler_task_id", None),
            tracking_uri=(
                tracking_config.get("tracking_uri")
                or tracking_config.get("mlflow_tracking_uri")
            ),
            tracking_experiment=(
                tracking_config.get("tracking_experiment")
                or tracking_config.get("mlflow_experiment")
            ),
            metadata={
                **dict(getattr(spec, "metadata", {}) or {}),
                "scheduler_num_partitions": int(getattr(scheduler_context, "num_partitions", 1)),
                "requested_num_remote_workers": int(requested_topology.num_remote_workers),
                "resolved_num_remote_workers": int(topology.num_remote_workers),
            },
        ),
        topology=topology,
        partition_event_configs=partition_event_configs,
        metadata=dict(getattr(spec, "metadata", {}) or {}),
        **training_kwargs,
    )
    return PpoTrainingSpec(
        run=training_run,
        env_config=_base_env_config(spec, execution_units),
        evaluation_partition_event_configs=dict(
            _mapping_value(backend_config, "evaluation_partition_event_configs", {}) or {}
        ),
        **rllib_kwargs,
    )


__all__ = ["build_rllib_training_spec_from_run"]
