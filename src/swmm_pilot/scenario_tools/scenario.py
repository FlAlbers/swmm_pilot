"""Public scenario contract plus scenario-to-runtime preparation helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from swmm_pilot.orchestration import EventSpec
from swmm_pilot.env.signal_registry import (
    observation_normalization_metadata,
    observation_spec_rows,
)


@dataclass(frozen=True)
class Scenario:
    """Public task definition used to build training and execution specs.

    Attributes:
        inp_path: SWMM input file. Remove ``[CONTROLS]`` rules for the assets
            the agent controls.
        observation_spec: Signals that form the observation vector, in order.
        control_specs: Controllable assets and their admissible settings.
        metrics: Composed signals evaluated every control step; wrap them in
            ``.track_as_metric()`` to report them.
        reward_fn: Custom reward callable. Mutually exclusive with ``metric_reward``.
        metric_reward: Reward over metric names, usually
            ``reward.weighted_step_penalty(...)``.
        train_events: Events used for training episodes.
        eval_events: Events used for validation.
        control_interval_sec: Seconds of simulation between agent decisions.
        step_info_signals: Extra signals added to each step's ``info``.
        episode_summary_signals: Extra signals added to the episode summary.
        metadata: Values recorded in the run manifest, such as event-selection
            settings.
        env_options: Extra keyword arguments passed unchanged to ``SwmmGym``,
            for example ``{"action_encoding": "joint_discrete"}``.
    """

    inp_path: str | Path
    observation_spec: Sequence[Any] = field(default_factory=tuple)
    control_specs: Sequence[Any] = field(default_factory=tuple)
    metrics: Sequence[Any] = field(default_factory=tuple)
    reward_fn: Any | None = None
    metric_reward: Any | None = None
    train_events: Sequence[EventSpec] = field(default_factory=tuple)
    eval_events: Sequence[EventSpec] = field(default_factory=tuple)
    control_interval_sec: int = 60
    step_info_signals: Sequence[Any] = field(default_factory=tuple)
    episode_summary_signals: Sequence[Any] = field(default_factory=tuple)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    env_options: Mapping[str, Any] = field(default_factory=dict)

    @property
    def base_input_file(self) -> Path:
        """Return the resolved base SWMM input path."""
        return Path(self.inp_path)

    def build_env_config(self) -> dict[str, Any]:
        """Build the env config payload consumed by runtime code."""
        env_config = {
            "inp_path": str(self.base_input_file),
            "observation_spec": list(self.observation_spec),
            "control_specs": list(self.control_specs),
            "control_interval_sec": int(self.control_interval_sec),
        }
        if self.metrics:
            env_config["metrics"] = list(self.metrics)
        if self.reward_fn is not None:
            env_config["reward_fn"] = self.reward_fn
        if self.metric_reward is not None:
            env_config["metric_reward"] = self.metric_reward
        if self.step_info_signals:
            env_config["step_info_signal_refs"] = list(self.step_info_signals)
        if self.episode_summary_signals:
            env_config["episode_summary_signal_refs"] = list(self.episode_summary_signals)
        env_config.update(dict(self.env_options))
        return env_config


@dataclass(frozen=True)
class ScenarioTrainingInputs:
    """Bridge from public scenario API to current runtime-facing training inputs."""

    scenario: Scenario
    env_config: dict[str, Any]
    partition_event_configs: dict[int, tuple[dict[str, Any], ...]]
    evaluation_partition_event_configs: dict[int, tuple[dict[str, Any], ...]]
    metadata: dict[str, Any]

    @property
    def num_partitions(self) -> int:
        """Return the max partition count needed across train and eval events."""
        return max(
            len(self.partition_event_configs),
            len(self.evaluation_partition_event_configs),
            1,
        )

    @property
    def num_evaluation_events(self) -> int:
        """Return the total count of configured evaluation events."""
        return sum(len(events) for events in self.evaluation_partition_event_configs.values())


def compose_observation_spec(
    base_spec: Sequence[Any],
    *,
    include: Sequence[Any] = (),
    exclude_prefixes: Sequence[str] = (),
) -> list[Any]:
    """Return one observation spec with simple generic include/exclude composition."""
    refs = list(base_spec)
    if exclude_prefixes:
        refs = [
            ref
            for ref in refs
            if not any(str(ref).startswith(prefix) for prefix in exclude_prefixes)
        ]
    if include:
        refs.extend(include)
    return refs


def _event_spec_to_event_config(event: EventSpec) -> dict[str, Any]:
    """Translate one public event spec into the env event-config shape."""
    event_config = {
        "event_id": str(event.event_id),
        "inp_path": str(event.base_input_file),
    }
    if event.overrides:
        event_config["input_overrides"] = dict(event.overrides)
    for source_key, target_key in (
        ("hotstart_path", "hotstart_path"),
        ("forecast_path", "forecast_path"),
        ("precip_forecast_path", "forecast_path"),
    ):
        value = event.metadata.get(source_key)
        if value is not None:
            event_config[target_key] = str(value)
    return event_config


def build_partition_event_configs(
    events: Sequence[EventSpec],
    *,
    num_partitions: int | None = None,
) -> dict[int, tuple[dict[str, Any], ...]]:
    """Assign explicit event lists to compact RLlib partition configs."""
    if not events:
        return {}
    partition_count = int(num_partitions) if num_partitions is not None else len(events)
    if partition_count < 1:
        raise ValueError("num_partitions must be at least 1 when events are provided")
    buckets: list[list[dict[str, Any]]] = [[] for _ in range(partition_count)]
    for index, event in enumerate(events):
        buckets[index % partition_count].append(_event_spec_to_event_config(event))
    return {
        partition_index: tuple(configs)
        for partition_index, configs in enumerate(buckets)
        if configs
    }


def prepare_scenario_training_inputs(
    scenario: Scenario,
    *,
    train_event_partitions: int | None = None,
    eval_event_partitions: int | None = None,
    metadata_updates: Mapping[str, Any] | None = None,
) -> ScenarioTrainingInputs:
    """Convert a public scenario into the current runtime-facing training payloads."""
    partition_event_configs = build_partition_event_configs(
        scenario.train_events,
        num_partitions=train_event_partitions,
    )
    evaluation_partition_event_configs = build_partition_event_configs(
        scenario.eval_events,
        num_partitions=eval_event_partitions,
    )
    metadata = dict(scenario.metadata)
    metadata.update(
        {
            "base_input_file": str(Path(scenario.inp_path)),
            "observation_spec": tuple(scenario.observation_spec),
            "control_specs": tuple(scenario.control_specs),
            "metrics": tuple(scenario.metrics),
            "step_info_signal_refs": tuple(scenario.step_info_signals),
            "episode_summary_signal_refs": tuple(scenario.episode_summary_signals),
            "train_event_ids": tuple(event.event_id for event in scenario.train_events),
            "eval_event_ids": tuple(event.event_id for event in scenario.eval_events),
        }
    )
    normalization_metadata = observation_normalization_metadata(scenario.observation_spec)
    if normalization_metadata is not None:
        metadata.setdefault("observation_normalization", normalization_metadata)
    metadata.setdefault(
        "observation_spec_rows",
        tuple(observation_spec_rows(scenario.observation_spec)),
    )
    if metadata_updates:
        metadata.update(dict(metadata_updates))
    return ScenarioTrainingInputs(
        scenario=scenario,
        env_config=scenario.build_env_config(),
        partition_event_configs=partition_event_configs,
        evaluation_partition_event_configs=evaluation_partition_event_configs,
        metadata=metadata,
    )


__all__ = [
    "Scenario",
    "ScenarioTrainingInputs",
    "build_partition_event_configs",
    "compose_observation_spec",
    "prepare_scenario_training_inputs",
]
