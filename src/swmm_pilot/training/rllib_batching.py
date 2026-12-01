"""Shared RLlib batch-sizing and complete-episode topology helpers."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, Mapping, Sequence

from swmm_pilot.scenario_tools.events import max_control_steps_per_event

from .specs import DistributedTopology, TrainingSpec


DEFAULT_AUTO_TRAIN_BATCH_SIZE_PER_LEARNER = 16_384
DEFAULT_SWMM_ROLLOUT_FRAGMENT_LENGTH = 64


def resolve_train_batch_size_per_learner(
    training_spec: TrainingSpec,
    *,
    raw_algorithm_config: Mapping[str, Any] | None = None,
) -> int:
    """Return the effective train-batch target for one learner.

    Framework-managed curated configs default to one stable batch target instead
    of scaling the batch with rollout-worker count or the longest scenario
    event. This keeps PPO/SAC update cadence more stable across different event
    splits and different cluster sizes.
    """
    algorithm = training_spec.algorithm
    if algorithm.train_batch_size_per_learner is not None:
        return max(1, int(algorithm.train_batch_size_per_learner))
    raw_algorithm_config = dict(raw_algorithm_config or {})
    if "train_batch_size_per_learner" in raw_algorithm_config:
        return max(1, int(raw_algorithm_config["train_batch_size_per_learner"]))
    if "train_batch_size" in raw_algorithm_config:
        return max(1, int(raw_algorithm_config["train_batch_size"]))
    multiplier = max(1, int(getattr(algorithm, "train_batch_size_multiplier", 1)))
    if training_spec.rllib.mode == "native":
        return multiplier
    return DEFAULT_AUTO_TRAIN_BATCH_SIZE_PER_LEARNER * multiplier


def resolve_train_event_max_steps(training_spec: TrainingSpec) -> int:
    """Return the longest train-event length in control steps."""
    return _resolve_event_max_steps(
        tuple(getattr(training_spec.scenario, "train_events", ())),
        control_interval_sec=int(
            getattr(training_spec.scenario, "control_interval_sec", 60) or 60
        ),
    )


def resolve_eval_event_max_steps(training_spec: TrainingSpec) -> int:
    """Return the longest eval-event length in control steps."""
    return _resolve_event_max_steps(
        tuple(getattr(training_spec.scenario, "eval_events", ())),
        control_interval_sec=int(
            getattr(training_spec.scenario, "control_interval_sec", 60) or 60
        ),
    )


def resolve_rollout_fragment_length(training_spec: TrainingSpec) -> int:
    """Return the default per-runner rollout target for curated RLlib configs.

    We keep this explicit instead of delegating to RLlib's ``"auto"`` mode so
    the framework has a stable lower bound for temporal context and a stable
    batch-assembly target across cluster sizes. With ``complete_episodes``, RLlib
    may still return full events that are longer than this target.
    """
    if training_spec.sampling.fragment_length is not None:
        return max(1, int(training_spec.sampling.fragment_length))
    return DEFAULT_SWMM_ROLLOUT_FRAGMENT_LENGTH


def resolve_complete_episode_topology(
    topology: DistributedTopology,
    *,
    max_train_event_steps: int,
    target_train_batch_size_per_learner: int,
) -> DistributedTopology:
    """Return a rollout topology that won't grossly overshoot one full batch.

    With `batch_mode="complete_episodes"`, each rollout worker contributes at
    least one full episode to one synchronous sample call. If the rollout-worker
    count is much larger than `target_batch / event_steps`, total sampled steps
    per training iteration still balloon even when RLlib uses
    `rollout_fragment_length="auto"`. This helper caps total rollout workers to
    a value that stays roughly aligned with the target train batch.
    The target batch remains a heuristic budget, not a hard upper bound, when
    full episodes are longer than one fragment target.
    """
    event_steps = max(1, int(max_train_event_steps))
    target_batch = max(1, int(target_train_batch_size_per_learner))
    max_total_rollout_workers = max(1, int(math.floor((target_batch / event_steps) + 0.5)))
    local_worker_count = 1 if bool(topology.create_local_worker) else 0
    max_remote_workers = max(0, max_total_rollout_workers - local_worker_count)
    resolved_remote_workers = min(int(topology.num_remote_workers), max_remote_workers)
    if resolved_remote_workers == int(topology.num_remote_workers):
        return topology
    return replace(topology, num_remote_workers=resolved_remote_workers)


def _resolve_event_max_steps(
    events: Sequence[Any],
    *,
    control_interval_sec: int,
) -> int:
    if not events:
        return 1
    try:
        return max_control_steps_per_event(
            control_interval_sec=int(control_interval_sec),
            event_duration_days=None,
            events=tuple(events),
        )
    except ValueError:
        return 1
