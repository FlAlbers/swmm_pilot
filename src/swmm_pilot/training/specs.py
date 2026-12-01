"""Training-layer specs and distributed topology models."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Sequence


def default_mlflow_tracking_uri(shared_root: str | Path) -> str:
    """Return the default local SQLite MLflow URI under one shared root."""

    tracking_dir = (Path(shared_root).resolve() / "tracking").resolve()
    tracking_dir.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{(tracking_dir / 'mlflow.db').resolve().as_posix()}"


def default_swmm_rllib_env_runner_overrides() -> dict[str, Any]:
    """Return SWMM-safe RLlib EnvRunner defaults.

    SWMM/PySWMM can retain native process memory across many episode resets.
    EnvRunner restart support lets long runs recycle worker processes without
    losing the whole training job.
    """
    return {
        "restart_failed_env_runners": True,
        "ignore_env_runner_failures": True,
        "max_num_env_runner_restarts": 1000,
        "delay_between_env_runner_restarts_s": 0.0,
    }


@dataclass(frozen=True)
class DistributedTopology:
    """Backend-agnostic rollout/learner topology for one training run.

    Each rollout worker runs one SWMM simulation in its own process and needs
    one CPU core. Use :meth:`remote_only` for parallel training and
    :meth:`local_only` for debugging in the driver process.

    Attributes:
        num_remote_workers: Rollout worker processes. Capped at the number of
            training-event partitions.
        create_local_worker: Also sample in the driver process.
        num_learners: Learner processes that update the policy.
        num_gpus: GPUs requested for the run (passed to RLlib ``resources``).
    """

    num_remote_workers: int = 0
    create_local_worker: bool = True
    num_learners: int = 1
    num_gpus: float = 0.0

    @classmethod
    def remote_only(
        cls,
        num_remote_workers: int,
        *,
        num_learners: int = 1,
        num_gpus: float = 0.0,
    ) -> "DistributedTopology":
        """Build a topology with rollout work only on remote workers."""
        return cls(
            num_remote_workers=int(num_remote_workers),
            create_local_worker=False,
            num_learners=int(num_learners),
            num_gpus=float(num_gpus),
        )

    @classmethod
    def local_only(
        cls,
        *,
        num_learners: int = 1,
        num_gpus: float = 0.0,
    ) -> "DistributedTopology":
        """Build a topology with one local rollout worker and no remote workers."""
        return cls(
            num_remote_workers=0,
            create_local_worker=True,
            num_learners=int(num_learners),
            num_gpus=float(num_gpus),
        )

    @property
    def total_rollout_workers(self) -> int:
        """Return the total number of rollout workers including the local one."""
        return int(self.num_remote_workers) + (1 if self.create_local_worker else 0)


def resolve_partition_compatible_topology(
    topology: DistributedTopology,
    *,
    train_partition_count: int,
) -> DistributedTopology:
    """Return one rollout topology that does not oversubscribe train partitions."""
    partition_count = max(1, int(train_partition_count))
    local_worker_count = 1 if bool(topology.create_local_worker) else 0
    max_remote_workers = max(0, partition_count - local_worker_count)
    resolved_remote_workers = min(int(topology.num_remote_workers), max_remote_workers)
    if resolved_remote_workers == int(topology.num_remote_workers):
        return topology
    return replace(topology, num_remote_workers=resolved_remote_workers)


@dataclass(frozen=True)
class TrainingRunContext:
    """Stable run identity and scheduler metadata for one training execution.

    Path-like inputs are accepted for ``output_root`` and normalized to
    ``pathlib.Path`` for internal use.
    """

    experiment_id: str
    run_id: str
    output_root: str | Path
    partition_index: int = 0
    num_partitions: int = 1
    scheduler_job_id: str | None = None
    scheduler_task_id: str | None = None
    tracking_uri: str | None = None
    tracking_experiment: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Normalize path-like inputs to the internal runtime types."""
        object.__setattr__(self, "output_root", Path(self.output_root))


@dataclass(frozen=True)
class TrainingRunSpec:
    """Backend-agnostic training spec consumed by training runtime helpers."""

    context: TrainingRunContext
    topology: DistributedTopology = field(default_factory=DistributedTopology)
    training_iterations: int = 1
    train_batch_size_per_learner: int = 256
    max_env_steps: int | None = None
    max_wall_time_s: float | None = None
    framework: str = "torch"
    partition_event_configs: Mapping[int, Sequence[Mapping[str, Any]]] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RunConfig:
    """User-facing identity and output config for one training run.

    Attributes:
        experiment_id: Groups runs; outputs go to ``<output_root>/<experiment_id>/``.
        run_id: Name of this run; the trial directory starts with it.
        output_root: Absolute directory for all runs, usually ``<shared_root>/runs``.
    """

    experiment_id: str
    run_id: str
    output_root: str | Path

    @property
    def resolved_output_root(self) -> Path:
        """Return the output root as a concrete path."""
        return Path(self.output_root)


@dataclass(frozen=True)
class TrackingConfig:
    """Optional experiment tracking settings.

    Attributes:
        tracking_uri: MLflow tracking URI, for example
            ``sqlite:///.../tracking/mlflow.db``. ``None`` disables tracking.
            Requires the ``tracking`` extra.
        tracking_experiment: MLflow experiment name.
    """

    tracking_uri: str | None = None
    tracking_experiment: str | None = None


@dataclass(frozen=True)
class MetricTrackingConfig:
    """How episode-level metrics flow into RLlib/MLflow tracking surfaces."""

    metric_profile: str = "streamlined"
    extra_metric_aliases: Mapping[str, str] = field(default_factory=dict)
    event_metric_info_keys: Sequence[str] = field(default_factory=tuple)
    mlflow_log_all_event_metrics: bool = False
    mlflow_event_metric_allowlist: Sequence[str] = field(default_factory=tuple)
    episode_metric_specs: Sequence[Any] | None = None


@dataclass(frozen=True)
class EvaluationConfig:
    """Framework-facing evaluation policy.

    Duration and env-runner count can be left unset and derived from the
    scenario's evaluation event list.

    Attributes:
        interval: Validate every ``interval`` training iterations. ``0``
            disables validation; it is also disabled when the scenario has no
            ``eval_events``.
        duration: Validation episodes per round. Defaults to one per
            evaluation event.
        duration_unit: ``"episodes"`` or ``"timesteps"`` (RLlib semantics).
        num_env_runners: Parallel validation workers. Derived when unset.
        sample_timeout_s: Timeout for one validation round.
        force_final_evaluation: Also validate after the last iteration.
        train_event_partitions: Number of partitions the training events are
            split into for workers. Defaults to one per event.
        eval_event_partitions: Same for evaluation events.
    """

    interval: int = 1
    duration: int | None = None
    duration_unit: str = "episodes"
    num_env_runners: int | None = None
    sample_timeout_s: float | None = None
    force_final_evaluation: bool = False
    train_event_partitions: int | None = None
    eval_event_partitions: int | None = None


@dataclass(frozen=True)
class SamplingConfig:
    """Framework-facing rollout collection policy.

    Attributes:
        preserve_episodes: Sample whole events (RLlib
            ``batch_mode="complete_episodes"``) instead of fixed-length
            fragments (``"truncate_episodes"``).
        fragment_length: Rollout fragment length in control steps. Uses the
            framework default when unset.
        sample_timeout_s: Timeout for one sampling call; raise it for slow
            models or long events.
    """

    preserve_episodes: bool = True
    fragment_length: int | None = None
    sample_timeout_s: float | None = 300.0


@dataclass(frozen=True)
class EpisodeArtifactConfig:
    """Per-phase episode-artifact persistence configuration.

    Modes: ``"none"`` writes nothing, ``"summary"`` writes per-episode summary
    CSVs, and ``"full"`` writes per-step CSV logs plus the SWMM ``.inp``,
    ``.out``, and ``.rpt`` files of every episode.

    Attributes:
        train_episode_artifact_mode: Mode for training episodes.
        eval_episode_artifact_mode: Mode for validation episodes.
        full_artifacts_every_n_episodes: With ``"summary"``, additionally write
            full artifacts every *n* episodes.
    """

    train_episode_artifact_mode: str = "none"
    eval_episode_artifact_mode: str = "full"
    full_artifacts_every_n_episodes: int | None = None

    def __post_init__(self) -> None:
        valid_modes = {"none", "summary", "full"}
        if self.train_episode_artifact_mode not in valid_modes:
            raise ValueError(
                "train_episode_artifact_mode must be 'none', 'summary', or 'full'."
            )
        if self.eval_episode_artifact_mode not in valid_modes:
            raise ValueError(
                "eval_episode_artifact_mode must be 'none', 'summary', or 'full'."
            )
        if self.full_artifacts_every_n_episodes is not None and int(
            self.full_artifacts_every_n_episodes
        ) < 1:
            raise ValueError("full_artifacts_every_n_episodes must be >= 1.")


@dataclass(frozen=True)
class CheckpointConfig:
    """Checkpoint retention policy for Tune/RLlib runs.

    Attributes:
        frequency: Save a checkpoint every ``frequency`` iterations. ``0``
            saves none during training.
        num_to_keep: Keep only the most recent checkpoints; ``None`` keeps all.
        at_end: Save a checkpoint after the last iteration.
    """

    frequency: int = 0
    num_to_keep: int | None = 3
    at_end: bool = True


@dataclass(frozen=True)
class RllibBackendConfig:
    """RLlib-specific backend/runtime config.

    ``mode="merge"`` keeps the normal swmm_pilot-derived RLlib defaults for
    sampling, evaluation, and environment wiring, then overlays any raw RLlib
    overrides from this config.

    ``mode="native"`` is intended for ``RllibAlgorithmConfig`` and makes the
    user-supplied RLlib algorithm config authoritative for the algorithm-side
    configuration surface.
    """

    mode: str = "merge"
    env_name: str = "swmm_gym"
    cap_complete_episode_workers: bool = True
    env_runner: Mapping[str, Any] = field(default_factory=dict)
    algo_config: Mapping[str, Any] = field(default_factory=dict)
    tune: Mapping[str, Any] = field(default_factory=dict)
    multi_agent_config: Mapping[str, Any] = field(default_factory=dict)
    callbacks_class: type | None = None

    def __post_init__(self) -> None:
        if self.mode not in {"merge", "native"}:
            raise ValueError(
                "RllibBackendConfig.mode must be 'merge' or 'native'. "
                "Use 'merge' for framework-managed RLlib config with optional "
                "raw overrides, or 'native' together with RllibAlgorithmConfig "
                "for user-managed RLlib algorithm config."
            )


@dataclass(frozen=True)
class AlgorithmSpec:
    """Framework-facing algorithm base contract.

    Concrete algorithm configs identify themselves through ``algorithm_key`` so
    generic training compilation can dispatch without hardcoding config types.
    """

    algorithm_key: str = field(init=False, default="")
    framework: str = "torch"
    train_batch_size_per_learner: int | None = None
    train_batch_size_multiplier: int = 1


@dataclass(frozen=True)
class RllibAlgorithmConfig(AlgorithmSpec):
    """RLlib algorithm config passthrough.

    Use this when you want to configure an RLlib algorithm directly instead of
    going through a curated swmm_pilot wrapper such as ``PpoConfig`` or
    ``SacConfig``.

    Combined with ``RllibBackendConfig(mode="native")`` this becomes the
    user-managed RLlib path. Combined with ``mode="merge"`` it lets you keep
    framework-derived training defaults while layering raw RLlib overrides on
    top.
    """

    algorithm_key: str = field(init=False, default="rllib")
    algorithm_name: str = "PPO"
    config: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PpoConfig(AlgorithmSpec):
    """Framework-facing PPO config with derived-but-overridable batch sizing.

    Attributes:
        learning_rate: RLlib ``lr``; RLlib default when ``None``.
        gamma: Discount factor; RLlib default when ``None``.
        minibatch_size: SGD minibatch size in control steps.
        num_epochs: SGD passes over each training batch.
        network_hidden_layers: Hidden layer widths of the policy and value networks.
        network_activation: Activation function, for example ``"relu"`` or ``"tanh"``.
        train_batch_size_per_learner: Control steps per training batch; derived
            from the events and workers when ``None``.
    """

    algorithm_key: str = field(init=False, default="ppo")
    learning_rate: float | None = None
    gamma: float | None = None
    minibatch_size: int = 128
    num_epochs: int = 30
    network_hidden_layers: Sequence[int] = (128, 128)
    network_activation: str = "relu"


@dataclass(frozen=True)
class SacConfig(AlgorithmSpec):
    """Framework-facing SAC config for continuous or discrete RLlib runs.

    The default RLModule uses shared encoder settings: actor and critic hidden
    layers and activations must match. Continuous critics also retain RLlib's
    native action encoder and fusion network.
    """

    algorithm_key: str = field(init=False, default="sac")
    learning_rate: float | None = None
    actor_learning_rate: float | None = None
    critic_learning_rate: float | None = None
    gamma: float | None = None
    actor_hidden_layers: Sequence[int] = (256, 256)
    critic_hidden_layers: Sequence[int] = (256, 256)
    actor_hidden_activation: str = "relu"
    critic_hidden_activation: str = "relu"
    tau: float | None = None
    num_steps_sampled_before_learning_starts: int | None = None
    replay_buffer_capacity: int | None = None
    training_intensity: float | None = None


@dataclass(frozen=True)
class TrainingSpec:
    """Framework-facing training contract.

    This is the main authoring surface. Backend-specific runtime specs can be
    compiled from it.

    Attributes:
        scenario: The :class:`~swmm_pilot.scenario_tools.Scenario` to train on.
        run: Experiment and run names and the output directory.
        algorithm: :class:`PpoConfig`, :class:`SacConfig`, or
            :class:`RllibAlgorithmConfig`.
        topology: Rollout workers and learners.
        evaluation: Validation schedule on ``scenario.eval_events``.
        sampling: How rollouts are collected.
        tracking: Optional MLflow tracking.
        metric_tracking: Which episode metrics are reported to RLlib and MLflow.
        episode_artifacts: Which episodes write logs and SWMM files.
        checkpointing: Checkpoint frequency and retention.
        rllib: Raw RLlib overrides; see the training-overrides guide.
        training_iterations: Stop after this many iterations.
        max_env_steps: Stop after this many sampled control steps, if set.
        max_wall_time_s: Stop after this many seconds, if set.
        metadata: Extra values recorded in the run manifest.
        seed: Passed to RLlib as ``seed`` unless ``rllib.algo_config`` sets one.
    """

    scenario: Any
    run: RunConfig
    algorithm: AlgorithmSpec
    topology: DistributedTopology = field(default_factory=DistributedTopology)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    metric_tracking: MetricTrackingConfig = field(default_factory=MetricTrackingConfig)
    episode_artifacts: EpisodeArtifactConfig = field(default_factory=EpisodeArtifactConfig)
    checkpointing: CheckpointConfig = field(default_factory=CheckpointConfig)
    rllib: RllibBackendConfig = field(default_factory=RllibBackendConfig)
    training_iterations: int = 1
    max_env_steps: int | None = None
    max_wall_time_s: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    seed: int | None = field(default=None, kw_only=True)


@dataclass(frozen=True)
class TuneSpec:
    """Framework-facing Tune study built from one base ``TrainingSpec``.

    The search-space values should use Ray Tune's own parameter classes such as
    ``tune.choice(...)`` or ``tune.grid_search(...)``. The search-space keys use
    dotted framework field paths rooted at ``TrainingSpec``.
    """

    base: TrainingSpec
    metric: str
    mode: str
    search_space: Mapping[str, Any]
    name: str | None = None
    num_samples: int = 1
    scheduler: Any | None = None
    search_alg: Any | None = None
    max_concurrent_trials: int | None = 1

    def __post_init__(self) -> None:
        if self.mode not in {"min", "max"}:
            raise ValueError("TuneSpec.mode must be 'min' or 'max'.")
        if int(self.num_samples) < 1:
            raise ValueError("TuneSpec.num_samples must be >= 1.")


@dataclass(frozen=True)
class WorkerAssignment:
    """Assignment of one or more partitions to one rollout worker."""

    worker_index: int
    owned_partition_indices: Sequence[int]
    owned_event_ids: Sequence[str] = field(default_factory=tuple)


@dataclass(frozen=True)
class TrainingRunResult:
    """High-level result for one backend training run."""

    experiment_id: str
    run_id: str
    backend_name: str
    output_dir: str
    total_rollout_workers: int
    partition_count: int
    metadata: Mapping[str, Any] = field(default_factory=dict)


__all__ = [
    "AlgorithmSpec",
    "CheckpointConfig",
    "default_mlflow_tracking_uri",
    "DistributedTopology",
    "EvaluationConfig",
    "EpisodeArtifactConfig",
    "MetricTrackingConfig",
    "PpoConfig",
    "RllibAlgorithmConfig",
    "RllibBackendConfig",
    "RunConfig",
    "resolve_partition_compatible_topology",
    "SacConfig",
    "SamplingConfig",
    "TrackingConfig",
    "TrainingRunContext",
    "TrainingRunResult",
    "TrainingRunSpec",
    "TrainingSpec",
    "TuneSpec",
    "WorkerAssignment",
]
