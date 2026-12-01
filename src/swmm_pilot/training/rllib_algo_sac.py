"""SAC-specific RLlib config and algorithm builders for SWMM training."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from swmm_pilot.env.env_contract import (
    EpisodeMetricSpec,
    build_metric_episode_metric_specs,
    default_rllib_episode_metrics,
    merge_episode_metric_specs,
)
from swmm_pilot.training import TrainingRunContext
from swmm_pilot.training.rllib_callbacks import build_swmm_callbacks_class

from .rllib_batching import (
    resolve_complete_episode_topology,
    resolve_eval_event_max_steps,
    resolve_train_batch_size_per_learner,
    resolve_train_event_max_steps,
    resolve_rollout_fragment_length,
)
from .rllib_algo_ppo import (
    _apply_env_runner_overrides,
    _apply_env_runner_topology,
    _build_train_and_eval_env_config,
    curated_rllib_metric_keys,
    ensure_env_registered,
    preview_decoded_action,
    validate_rllib_ppo_spec,
)
from .rllib_runtime_adapter import RllibRuntimeAdapter
from .specs import (
    SacConfig,
    TrainingRunSpec,
    TrainingSpec,
    default_swmm_rllib_env_runner_overrides,
    resolve_partition_compatible_topology,
)


def _import_rllib_sac_symbols():
    """Import RLlib SAC symbols or raise one actionable compatibility error."""
    try:
        from ray.rllib.algorithms.sac import SAC, SACConfig
    except ModuleNotFoundError as exc:
        try:
            import ray

            ray_version = getattr(ray, "__version__", "unknown")
        except Exception:
            ray_version = "unknown"
        raise ModuleNotFoundError(
            "RLlib SAC backend is not available in installed Ray build "
            f"(ray=={ray_version}). Install a Ray build that exposes "
            "`ray.rllib.algorithms.sac`."
        ) from exc
    return SAC, SACConfig


@dataclass(frozen=True)
class SacTrainingSpec:
    """Concrete RLlib SAC runtime spec for one training run."""

    run: TrainingRunSpec
    env_config: Mapping[str, Any]
    runtime_adapter_key: str = "sac"
    evaluation_partition_event_configs: Mapping[int, Sequence[Mapping[str, Any]]] = field(default_factory=dict)
    env_name: str = "swmm_gym"
    actor_hidden_layers: Sequence[int] = (256, 256)
    critic_hidden_layers: Sequence[int] = (256, 256)
    actor_hidden_activation: str = "relu"
    critic_hidden_activation: str = "relu"
    evaluation_interval: int = 1
    evaluation_duration: int = 1
    evaluation_duration_unit: str = "episodes"
    evaluation_num_env_runners: int = 0
    evaluation_sample_timeout_s: float | None = None
    force_final_evaluation: bool = False
    train_episode_artifact_mode: str = "none"
    eval_episode_artifact_mode: str = "full"
    full_artifacts_every_n_episodes: int | None = None
    checkpoint_frequency: int = 0
    checkpoint_num_to_keep: int | None = 3
    checkpoint_at_end: bool = True
    metric_profile: str = "streamlined"
    extra_metric_aliases: Mapping[str, str] = field(default_factory=dict)
    event_metric_info_keys: Sequence[str] = field(default_factory=tuple)
    mlflow_log_all_event_metrics: bool = False
    mlflow_event_metric_allowlist: Sequence[str] = field(default_factory=tuple)
    episode_metric_specs: Sequence[EpisodeMetricSpec] = field(
        default_factory=default_rllib_episode_metrics
    )
    callbacks_class: type | None = None
    env_runner_overrides: Mapping[str, Any] = field(
        default_factory=default_swmm_rllib_env_runner_overrides
    )
    algo_config_overrides: Mapping[str, Any] = field(default_factory=dict)
    multi_agent_config: Mapping[str, Any] = field(default_factory=dict)
    extra_tune_config: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_training_spec(
        cls,
        training_spec: TrainingSpec,
    ) -> "SacTrainingSpec":
        """Compile one generic framework training spec into SAC runtime spec."""
        if not isinstance(training_spec.algorithm, SacConfig):
            raise NotImplementedError(
                "Only SacConfig is currently supported by RLlib SAC backend."
            )
        if training_spec.rllib.mode != "merge":
            raise ValueError(
                "Curated SacConfig always uses the framework-managed RLlib path. "
                "If you want user-managed RLlib algorithm config, switch to "
                "RllibAlgorithmConfig with RllibBackendConfig(mode='native')."
            )

        from swmm_pilot.scenario_tools import prepare_scenario_training_inputs

        algorithm = training_spec.algorithm
        derived_metric_specs = build_metric_episode_metric_specs(
            tuple(getattr(training_spec.scenario, "metrics", ()))
        )
        prepared = prepare_scenario_training_inputs(
            training_spec.scenario,
            train_event_partitions=training_spec.evaluation.train_event_partitions,
            eval_event_partitions=training_spec.evaluation.eval_event_partitions,
            metadata_updates=training_spec.metadata,
        )
        run_metadata = dict(prepared.metadata)
        resolved_topology = resolve_partition_compatible_topology(
            training_spec.topology,
            train_partition_count=prepared.num_partitions,
        )
        target_train_batch_size_per_learner = resolve_train_batch_size_per_learner(
            training_spec
        )
        train_max_event_steps = resolve_train_event_max_steps(training_spec)
        eval_max_event_steps = resolve_eval_event_max_steps(training_spec)
        fragment_length = resolve_rollout_fragment_length(training_spec)
        if (
            training_spec.sampling.preserve_episodes
            and training_spec.rllib.cap_complete_episode_workers
        ):
            resolved_topology = resolve_complete_episode_topology(
                resolved_topology,
                max_train_event_steps=train_max_event_steps,
                target_train_batch_size_per_learner=target_train_batch_size_per_learner,
            )
        evaluation_interval = (
            int(training_spec.evaluation.interval)
            if getattr(training_spec.scenario, "eval_events", ())
            else 0
        )
        evaluation_duration = (
            int(training_spec.evaluation.duration)
            if training_spec.evaluation.duration is not None
            else max(1, len(getattr(training_spec.scenario, "eval_events", ())))
        )
        evaluation_num_env_runners = (
            int(training_spec.evaluation.num_env_runners)
            if training_spec.evaluation.num_env_runners is not None
            else (1 if getattr(training_spec.scenario, "eval_events", ()) else 0)
        )
        evaluation_sample_timeout_s = (
            float(training_spec.evaluation.sample_timeout_s)
            if training_spec.evaluation.sample_timeout_s is not None
            else (
                float(training_spec.sampling.sample_timeout_s)
                if training_spec.sampling.sample_timeout_s is not None
                else None
            )
        )
        run_metadata["requested_num_remote_workers"] = int(training_spec.topology.num_remote_workers)
        run_metadata["resolved_num_remote_workers"] = int(resolved_topology.num_remote_workers)
        run_metadata["create_local_worker"] = bool(resolved_topology.create_local_worker)
        run_metadata["total_rollout_workers"] = int(resolved_topology.total_rollout_workers)
        run_metadata["num_learners"] = int(resolved_topology.num_learners)
        run_metadata["num_gpus"] = float(resolved_topology.num_gpus)
        run_metadata["train_partition_count"] = len(prepared.partition_event_configs)
        run_metadata["train_max_event_steps"] = int(train_max_event_steps)
        run_metadata["eval_max_event_steps"] = int(eval_max_event_steps)
        run_metadata["evaluation_duration"] = int(evaluation_duration)
        run_metadata["evaluation_duration_unit"] = training_spec.evaluation.duration_unit
        run_metadata["evaluation_sample_timeout_s"] = evaluation_sample_timeout_s
        run_metadata["max_event_steps"] = max(int(train_max_event_steps), int(eval_max_event_steps))
        run_metadata["preserve_episodes"] = bool(training_spec.sampling.preserve_episodes)
        run_metadata["rollout_fragment_length"] = int(fragment_length)
        run_metadata["train_batch_size_per_learner"] = int(target_train_batch_size_per_learner)
        run_metadata["evaluation_num_env_runners"] = int(evaluation_num_env_runners)
        run_metadata["force_final_evaluation"] = bool(training_spec.evaluation.force_final_evaluation)
        algo_config_overrides = dict(training_spec.rllib.algo_config)
        if training_spec.seed is not None:
            algo_config_overrides.setdefault("seed", int(training_spec.seed))
        run_metadata["seed"] = algo_config_overrides.get("seed")
        run_context = TrainingRunContext(
            experiment_id=str(training_spec.run.experiment_id),
            run_id=str(training_spec.run.run_id),
            output_root=training_spec.run.resolved_output_root,
            num_partitions=prepared.num_partitions,
            tracking_uri=training_spec.tracking.tracking_uri,
            tracking_experiment=training_spec.tracking.tracking_experiment,
            metadata=run_metadata,
        )
        training_run = TrainingRunSpec(
            context=run_context,
            topology=resolved_topology,
            training_iterations=int(training_spec.training_iterations),
            train_batch_size_per_learner=target_train_batch_size_per_learner,
            max_env_steps=training_spec.max_env_steps,
            max_wall_time_s=training_spec.max_wall_time_s,
            framework=str(algorithm.framework),
            partition_event_configs=prepared.partition_event_configs,
            metadata=run_metadata,
        )
        env_runner_overrides = {
            **default_swmm_rllib_env_runner_overrides(),
            "batch_mode": (
                "complete_episodes"
                if training_spec.sampling.preserve_episodes
                else "truncate_episodes"
            ),
            "rollout_fragment_length": fragment_length,
        }
        if training_spec.sampling.sample_timeout_s is not None:
            env_runner_overrides["sample_timeout_s"] = float(
                training_spec.sampling.sample_timeout_s
            )
        env_runner_overrides.update(dict(training_spec.rllib.env_runner))
        if algorithm.gamma is not None:
            algo_config_overrides["gamma"] = float(algorithm.gamma)
        algo_config_overrides.setdefault(
            "train_batch_size_per_learner",
            int(training_run.train_batch_size_per_learner),
        )
        if algorithm.learning_rate is not None:
            algo_config_overrides.setdefault("actor_lr", float(algorithm.learning_rate))
            algo_config_overrides.setdefault("critic_lr", float(algorithm.learning_rate))
        if algorithm.actor_learning_rate is not None:
            algo_config_overrides["actor_lr"] = float(algorithm.actor_learning_rate)
        if algorithm.critic_learning_rate is not None:
            algo_config_overrides["critic_lr"] = float(algorithm.critic_learning_rate)
        if algorithm.tau is not None:
            algo_config_overrides["tau"] = float(algorithm.tau)
        if algorithm.num_steps_sampled_before_learning_starts is not None:
            algo_config_overrides["num_steps_sampled_before_learning_starts"] = int(
                algorithm.num_steps_sampled_before_learning_starts
            )
        if algorithm.training_intensity is not None:
            algo_config_overrides["training_intensity"] = float(
                algorithm.training_intensity
            )
        if algorithm.replay_buffer_capacity is not None:
            algo_config_overrides["replay_buffer_config"] = {
                "capacity": int(algorithm.replay_buffer_capacity)
            }
        return cls(
            run=training_run,
            env_config=prepared.env_config,
            evaluation_partition_event_configs=prepared.evaluation_partition_event_configs,
            env_name=training_spec.rllib.env_name,
            actor_hidden_layers=algorithm.actor_hidden_layers,
            critic_hidden_layers=algorithm.critic_hidden_layers,
            actor_hidden_activation=algorithm.actor_hidden_activation,
            critic_hidden_activation=algorithm.critic_hidden_activation,
            evaluation_interval=evaluation_interval,
            evaluation_duration=evaluation_duration,
            evaluation_duration_unit=training_spec.evaluation.duration_unit,
            evaluation_num_env_runners=evaluation_num_env_runners,
            evaluation_sample_timeout_s=evaluation_sample_timeout_s,
            force_final_evaluation=bool(training_spec.evaluation.force_final_evaluation),
            train_episode_artifact_mode=training_spec.episode_artifacts.train_episode_artifact_mode,
            eval_episode_artifact_mode=training_spec.episode_artifacts.eval_episode_artifact_mode,
            full_artifacts_every_n_episodes=training_spec.episode_artifacts.full_artifacts_every_n_episodes,
            checkpoint_frequency=int(training_spec.checkpointing.frequency),
            checkpoint_num_to_keep=training_spec.checkpointing.num_to_keep,
            checkpoint_at_end=bool(training_spec.checkpointing.at_end),
            metric_profile=training_spec.metric_tracking.metric_profile,
            extra_metric_aliases=training_spec.metric_tracking.extra_metric_aliases,
            event_metric_info_keys=training_spec.metric_tracking.event_metric_info_keys,
            mlflow_log_all_event_metrics=training_spec.metric_tracking.mlflow_log_all_event_metrics,
            mlflow_event_metric_allowlist=training_spec.metric_tracking.mlflow_event_metric_allowlist,
            episode_metric_specs=merge_episode_metric_specs(
                (
                    training_spec.metric_tracking.episode_metric_specs
                    if training_spec.metric_tracking.episode_metric_specs is not None
                    else default_rllib_episode_metrics()
                ),
                derived_metric_specs,
            ),
            callbacks_class=training_spec.rllib.callbacks_class,
            env_runner_overrides=env_runner_overrides,
            algo_config_overrides=algo_config_overrides,
            multi_agent_config=training_spec.rllib.multi_agent_config,
            extra_tune_config=training_spec.rllib.tune,
        )


def validate_rllib_sac_spec(
    spec: SacTrainingSpec,
    *,
    infer_partition_count,
) -> None:
    """Validate topology and the native SAC shared encoder configuration."""
    validate_rllib_ppo_spec(spec, infer_partition_count=infer_partition_count)
    if tuple(spec.actor_hidden_layers) != tuple(spec.critic_hidden_layers):
        raise ValueError(
            "RLlib's default SAC RLModule uses the same encoder architecture for "
            "actor and critics. Set actor_hidden_layers and critic_hidden_layers "
            "to the same values, or use RllibAlgorithmConfig with a custom RLModule."
        )
    if spec.actor_hidden_activation != spec.critic_hidden_activation:
        raise ValueError(
            "RLlib's default SAC RLModule requires matching actor_hidden_activation "
            "and critic_hidden_activation. Use RllibAlgorithmConfig with a custom "
            "RLModule for asymmetric architectures."
        )


def print_rllib_training_preview(
    spec: SacTrainingSpec,
    *,
    label: str = "rllib_training",
    extra: Mapping[str, Any] | None = None,
) -> None:
    """Print common setup, action, and worker-routing diagnostics for SAC run."""
    worker_index_offset = 0 if spec.run.topology.create_local_worker else 1
    setup = {
        "algorithm": "RLlib SAC",
        "experiment_id": spec.run.context.experiment_id,
        "run_id": spec.run.context.run_id,
        "output_root": str(spec.run.context.output_root),
        "num_partitions": spec.run.context.num_partitions,
        "total_rollout_workers": spec.run.topology.total_rollout_workers,
        "training_iterations": spec.run.training_iterations,
        "train_batch_size_per_learner": spec.run.train_batch_size_per_learner,
        "batch_mode": spec.env_runner_overrides.get("batch_mode"),
        "checkpoint_frequency": spec.checkpoint_frequency,
        "checkpoint_at_end": spec.checkpoint_at_end,
    }
    if extra:
        setup.update(dict(extra))
    from .assignment import build_worker_event_plan

    print(f"{label}_setup", setup)
    print(
        f"{label}_action_preview",
        preview_decoded_action(spec.env_config, env_name=spec.env_name),
    )
    print(
        f"{label}_worker_event_plan",
        build_worker_event_plan(
            num_partitions=spec.run.context.num_partitions,
            num_workers=spec.run.topology.total_rollout_workers,
            partition_event_configs=spec.run.partition_event_configs,
            worker_index_offset=worker_index_offset,
        ),
    )


def build_rllib_sac_config(
    spec: SacTrainingSpec,
    trial_dir: str,
    *,
    artifact_dir=None,
    infer_partition_count=None,
    build_worker_event_plan_if_needed=None,
):
    """Build one RLlib SAC config object from structured training spec."""
    if artifact_dir is None or infer_partition_count is None or build_worker_event_plan_if_needed is None:
        from .rllib_runtime import artifact_dir as _artifact_dir
        from .rllib_runtime import _build_worker_event_plan_if_needed as _build_worker_event_plan_if_needed
        from .rllib_runtime import _infer_partition_count as _infer_partition_count

        artifact_dir = artifact_dir or _artifact_dir
        infer_partition_count = infer_partition_count or _infer_partition_count
        build_worker_event_plan_if_needed = (
            build_worker_event_plan_if_needed or _build_worker_event_plan_if_needed
        )
    validate_rllib_sac_spec(spec, infer_partition_count=infer_partition_count)
    ensure_env_registered(spec.env_name)

    _, SACConfig = _import_rllib_sac_symbols()

    train_env_config, eval_env_config = _build_train_and_eval_env_config(
        spec,
        trial_dir,
        artifact_dir=artifact_dir,
        infer_partition_count=infer_partition_count,
        build_worker_event_plan_if_needed=build_worker_event_plan_if_needed,
    )
    algo_config = (
        SACConfig()
        .environment(env=spec.env_name, env_config=train_env_config)
        .callbacks(
            spec.callbacks_class
            or build_swmm_callbacks_class(
                spec.episode_metric_specs,
                event_metric_info_keys=spec.event_metric_info_keys,
            )
        )
        .framework(spec.run.framework)
        .resources(num_gpus=float(spec.run.topology.num_gpus))
        .debugging(log_sys_usage=False)
        .rl_module(
            model_config={
                "fcnet_hiddens": list(spec.actor_hidden_layers),
                "fcnet_activation": spec.actor_hidden_activation,
            },
        )
        .evaluation(
            evaluation_interval=int(spec.evaluation_interval),
            evaluation_duration=int(spec.evaluation_duration),
            evaluation_duration_unit=spec.evaluation_duration_unit,
            evaluation_sample_timeout_s=spec.evaluation_sample_timeout_s,
            evaluation_num_env_runners=int(spec.evaluation_num_env_runners),
            evaluation_config={
                "env_config": eval_env_config,
                "explore": False,
                "create_local_env_runner": int(spec.evaluation_num_env_runners) == 0,
            },
        )
    )
    if spec.multi_agent_config:
        algo_config = algo_config.multi_agent(**dict(spec.multi_agent_config))
    algo_config = _apply_env_runner_topology(
        algo_config,
        spec.run.topology,
        flatten_observations=not bool(spec.multi_agent_config),
    )
    algo_config = _apply_env_runner_overrides(algo_config, spec.env_runner_overrides)
    if spec.algo_config_overrides:
        algo_config = algo_config.update_from_dict(dict(spec.algo_config_overrides))
    return algo_config


def build_rllib_sac_algo(
    spec: SacTrainingSpec,
    trial_dir: str,
    *,
    artifact_dir=None,
    infer_partition_count=None,
    build_worker_event_plan_if_needed=None,
):
    """Build one RLlib SAC algorithm from structured training spec."""
    algo_config = build_rllib_sac_config(
        spec,
        trial_dir,
        artifact_dir=artifact_dir,
        infer_partition_count=infer_partition_count,
        build_worker_event_plan_if_needed=build_worker_event_plan_if_needed,
    )
    return algo_config.build_algo()


def build_tune_resource_request(
    spec: SacTrainingSpec,
    *,
    artifact_dir=None,
    infer_partition_count=None,
    build_worker_event_plan_if_needed=None,
):
    """Build Tune resource request using RLlib native placement-group logic."""
    SAC, _ = _import_rllib_sac_symbols()

    if artifact_dir is None or infer_partition_count is None or build_worker_event_plan_if_needed is None:
        from .rllib_runtime import artifact_dir as _artifact_dir
        from .rllib_runtime import _build_worker_event_plan_if_needed as _build_worker_event_plan_if_needed
        from .rllib_runtime import _infer_partition_count as _infer_partition_count

        artifact_dir = artifact_dir or _artifact_dir
        infer_partition_count = infer_partition_count or _infer_partition_count
        build_worker_event_plan_if_needed = (
            build_worker_event_plan_if_needed or _build_worker_event_plan_if_needed
        )
    placeholder_trial_dir = str(
        spec.run.context.output_root / spec.run.context.run_id / "_resource_probe"
    )
    algo_config = build_rllib_sac_config(
        spec,
        placeholder_trial_dir,
        artifact_dir=artifact_dir,
        infer_partition_count=infer_partition_count,
        build_worker_event_plan_if_needed=build_worker_event_plan_if_needed,
    )
    return SAC.default_resource_request(algo_config)


def _resolve_derived_train_batch_size(
    training_spec: TrainingSpec,
    *,
    metadata: Mapping[str, Any],
) -> int:
    del metadata
    return resolve_train_batch_size_per_learner(training_spec)


def build_runtime_param_space(spec: SacTrainingSpec) -> Mapping[str, Any]:
    """Return SAC-specific Tune param-space fields."""
    return {
        "algorithm": "RLlib SAC",
        "actor_hidden_layers": list(spec.actor_hidden_layers),
        "critic_hidden_layers": list(spec.critic_hidden_layers),
        "actor_hidden_activation": spec.actor_hidden_activation,
        "critic_hidden_activation": spec.critic_hidden_activation,
        **dict(spec.algo_config_overrides),
    }


def build_runtime_manifest_fields(spec: SacTrainingSpec) -> Mapping[str, Any]:
    """Return SAC-specific run-manifest fields."""
    return {
        "framework": spec.run.framework,
        "model_hidden_layers": spec.actor_hidden_layers,
        "model_activation": spec.actor_hidden_activation,
        "model_details": {
            "actor_network": {
                "hidden_layers": list(spec.actor_hidden_layers),
                "activation": spec.actor_hidden_activation,
            },
            "critic_network": {
                "hidden_layers": list(spec.critic_hidden_layers),
                "activation": spec.critic_hidden_activation,
            },
        },
        "training": {
            "training_iterations": spec.run.training_iterations,
            "seed": spec.run.context.metadata.get("seed"),
            "train_batch_size_per_learner": spec.run.train_batch_size_per_learner,
            "requested_num_remote_workers": spec.run.context.metadata.get("requested_num_remote_workers"),
            "resolved_num_remote_workers": spec.run.context.metadata.get("resolved_num_remote_workers"),
            "create_local_worker": spec.run.topology.create_local_worker,
            "total_rollout_workers": spec.run.topology.total_rollout_workers,
            "num_learners": spec.run.topology.num_learners,
            "num_gpus": spec.run.topology.num_gpus,
            "evaluation_num_env_runners": spec.evaluation_num_env_runners,
            "evaluation_duration": spec.evaluation_duration,
            "evaluation_duration_unit": spec.evaluation_duration_unit,
            "evaluation_sample_timeout_s": spec.evaluation_sample_timeout_s,
            "force_final_evaluation": spec.force_final_evaluation,
            "evaluation_interval": spec.evaluation_interval,
            "checkpoint_frequency": spec.checkpoint_frequency,
            "actor_hidden_layers": list(spec.actor_hidden_layers),
            "critic_hidden_layers": list(spec.critic_hidden_layers),
            "actor_hidden_activation": spec.actor_hidden_activation,
            "critic_hidden_activation": spec.critic_hidden_activation,
            **dict(spec.algo_config_overrides),
        },
    }


SAC_RUNTIME_ADAPTER = RllibRuntimeAdapter(
    runtime_adapter_key="sac",
    algorithm_label="RLlib SAC",
    run_type="rllib_sac",
    validate_spec=validate_rllib_sac_spec,
    build_algo=build_rllib_sac_algo,
    build_resource_request=build_tune_resource_request,
    curated_metric_keys=curated_rllib_metric_keys,
    build_param_space=build_runtime_param_space,
    build_manifest_fields=build_runtime_manifest_fields,
    preview_printer=print_rllib_training_preview,
)


__all__ = [
    "SAC_RUNTIME_ADAPTER",
    "SacTrainingSpec",
    "build_runtime_manifest_fields",
    "build_runtime_param_space",
    "build_rllib_sac_algo",
    "build_rllib_sac_config",
    "build_tune_resource_request",
    "curated_rllib_metric_keys",
    "ensure_env_registered",
    "preview_decoded_action",
    "print_rllib_training_preview",
    "validate_rllib_sac_spec",
]
