"""PPO-specific RLlib config and algorithm builders for SWMM training."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from swmm_pilot.env.env_contract import (
    EpisodeMetricSpec,
    build_metric_episode_metric_specs,
    default_rllib_episode_metrics,
    merge_episode_metric_specs,
)
from swmm_pilot.env.swmm_gym import SwmmGym
from swmm_pilot.env.swmm_multi_agent_gym import SwmmMultiAgentGym
from swmm_pilot.training.rllib_callbacks import build_swmm_callbacks_class

from .assignment import build_worker_event_plan
from .rllib_batching import (
    resolve_complete_episode_topology,
    resolve_eval_event_max_steps,
    resolve_train_batch_size_per_learner,
    resolve_train_event_max_steps,
    resolve_rollout_fragment_length,
)
from .rllib_metrics import resolve_curated_rllib_metric_keys
from .specs import (
    DistributedTopology,
    PpoConfig,
    TrainingRunSpec,
    TrainingSpec,
    default_swmm_rllib_env_runner_overrides,
    resolve_partition_compatible_topology,
)
from swmm_pilot.training import TrainingRunContext
from .rllib_runtime_adapter import RllibRuntimeAdapter

@dataclass(frozen=True)
class PpoTrainingSpec:
    """Concrete RLlib PPO runtime spec for one training run."""

    run: TrainingRunSpec
    env_config: Mapping[str, Any]
    runtime_adapter_key: str = "ppo"
    evaluation_partition_event_configs: Mapping[int, Sequence[Mapping[str, Any]]] = field(default_factory=dict)
    env_name: str = "swmm_gym"
    network_hidden_layers: Sequence[int] = (128, 128)
    network_activation: str = "relu"
    evaluation_interval: int = 1
    evaluation_duration: int = 1
    evaluation_duration_unit: str = "episodes"
    evaluation_num_env_runners: int = 0
    evaluation_sample_timeout_s: float | None = None
    force_final_evaluation: bool = False
    minibatch_size: int = 128
    num_epochs: int = 30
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
    ) -> "PpoTrainingSpec":
        """Compile one generic framework training spec into the PPO runtime spec."""
        if not isinstance(training_spec.algorithm, PpoConfig):
            raise NotImplementedError(
                "Only PpoConfig is currently supported by the RLlib PPO backend."
            )
        if training_spec.rllib.mode != "merge":
            raise ValueError(
                "Curated PpoConfig always uses the framework-managed RLlib path. "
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
        if algorithm.learning_rate is not None:
            algo_config_overrides["lr"] = float(algorithm.learning_rate)
        if algorithm.gamma is not None:
            algo_config_overrides["gamma"] = float(algorithm.gamma)
        return cls(
            run=training_run,
            env_config=prepared.env_config,
            evaluation_partition_event_configs=prepared.evaluation_partition_event_configs,
            env_name=training_spec.rllib.env_name,
            network_hidden_layers=algorithm.network_hidden_layers,
            network_activation=algorithm.network_activation,
            evaluation_interval=evaluation_interval,
            evaluation_duration=evaluation_duration,
            evaluation_duration_unit=training_spec.evaluation.duration_unit,
            evaluation_num_env_runners=evaluation_num_env_runners,
            evaluation_sample_timeout_s=evaluation_sample_timeout_s,
            force_final_evaluation=bool(training_spec.evaluation.force_final_evaluation),
            minibatch_size=int(algorithm.minibatch_size),
            num_epochs=int(algorithm.num_epochs),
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

_REGISTERED_ENV_NAMES: set[str] = set()


def curated_rllib_metric_keys(spec: PpoTrainingSpec) -> set[str]:
    """Return the active pass-through RLlib metric keys for one training spec."""
    return resolve_curated_rllib_metric_keys(
        metric_profile=spec.metric_profile,
        extra_metric_aliases=spec.extra_metric_aliases,
    )


def validate_rllib_ppo_spec(
    spec: PpoTrainingSpec,
    *,
    infer_partition_count,
) -> None:
    """Validate RLlib topology assumptions required by SwmmGym/PySWMM."""
    num_envs_per_worker = int(getattr(spec.run.topology, "num_envs_per_worker", 1))
    if num_envs_per_worker != 1:
        raise ValueError(
            "SwmmGym with PySWMM uses exactly one env per rollout worker process. "
            "Legacy num_envs_per_worker values other than 1 are not supported."
        )
    total_rollout_workers = int(spec.run.topology.total_rollout_workers)
    num_partitions = int(spec.run.context.num_partitions)
    eval_num_workers = (
        int(spec.evaluation_num_env_runners)
        if int(spec.evaluation_num_env_runners) > 0
        else 1
    )
    for label, partition_event_configs, worker_count, partition_count in (
        (
            "partition_event_configs",
            spec.run.partition_event_configs,
            total_rollout_workers,
            num_partitions,
        ),
        (
            "evaluation_partition_event_configs",
            spec.evaluation_partition_event_configs,
            eval_num_workers,
            infer_partition_count(spec.evaluation_partition_event_configs),
        ),
    ):
        if partition_event_configs and worker_count > partition_count:
            raise ValueError(
                "TrainingRunSpec requests more rollout workers than partitions while "
                f"using {label}. This would leave some workers "
                "unassigned and cause fallback event reuse."
            )
    if (
        int(spec.evaluation_interval) > 0
        and bool(spec.run.topology.create_local_worker)
        and int(spec.evaluation_num_env_runners) == 0
    ):
        raise ValueError(
            "SwmmGym with PySWMM cannot run evaluation in the local algorithm process "
            "while also training on a local rollout worker. Set "
            "evaluation_num_env_runners > 0 or disable evaluation."
        )


def prepare_env_config_for_worker(cfg: Any) -> dict[str, Any]:
    """Inject worker-specific event ownership into one env config."""
    env_config = dict(cfg)
    worker_index = int(_cfg_value(cfg, "worker_index", env_config.get("worker_index", 0)) or 0)
    env_index = int(_cfg_value(cfg, "vector_index", env_config.get("env_index", 0)) or 0)
    env_config.pop("vector_index", None)
    env_config.pop("_owned_partition_indices", None)
    env_config["worker_index"] = worker_index
    env_config["env_index"] = env_index

    worker_event_plan = env_config.pop("_worker_event_plan", None)
    if isinstance(worker_event_plan, dict):
        worker_payload = worker_event_plan.get(worker_index)
        if isinstance(worker_payload, dict):
            event_map = worker_payload.get("event_map") or {}
            event_order = worker_payload.get("event_order") or []
            if event_map:
                env_config["event_map"] = dict(event_map)
                env_config["event_order"] = list(event_order)
    return env_config


def ensure_env_registered(env_name: str = "swmm_gym") -> None:
    """Register one SWMM env name once for RLlib/Tune."""
    if env_name in _REGISTERED_ENV_NAMES:
        return

    from ray.tune.registry import register_env

    def _make_env(cfg):
        if isinstance(cfg, dict) and "env_config" in cfg and isinstance(cfg["env_config"], dict):
            cfg = cfg["env_config"]
        cfg = prepare_env_config_for_worker(cfg)
        return build_env_instance(env_name, cfg)

    register_env(env_name, _make_env)
    _REGISTERED_ENV_NAMES.add(env_name)


def build_env_instance(env_name: str, env_config: Mapping[str, Any]):
    """Build the configured SWMM env implementation."""
    if _is_multi_agent_env_name(env_name) or "agent_specs" in env_config:
        return SwmmMultiAgentGym(**dict(env_config))
    return SwmmGym(**dict(env_config))


def preview_decoded_action(
    env_config: Mapping[str, Any],
    *,
    env_name: str = "swmm_gym",
) -> dict[str, Any]:
    """Return one preview of how a sampled raw action decodes inside a SWMM env."""
    env = build_env_instance(env_name, dict(env_config))
    try:
        raw_action = env.action_space.sample()
        if isinstance(env, SwmmMultiAgentGym):
            decoded_by_agent = env._decode_multi_agent_action(raw_action)
            return {
                "raw_action": env._serialize_action(raw_action),
                "decoded_action": {
                    agent_id: {
                        target.resolved_label(): float(value)
                        for target, value in zip(
                            env._get_agent_spec(agent_id).control_specs,
                            decoded_by_agent[agent_id],
                        )
                    }
                    for agent_id in env.agent_ids
                },
            }
        decoded_action = env._decode_action(raw_action)
        return {
            "raw_action": np.asarray(raw_action).tolist(),
            "decoded_action": {
                target.resolved_label(): float(value)
                for target, value in zip(env.control_specs, decoded_action)
            },
        }
    finally:
        env.close()


def print_rllib_training_preview(
    spec: PpoTrainingSpec,
    *,
    label: str = "rllib_training",
    extra: Mapping[str, Any] | None = None,
) -> None:
    """Print common setup, action, and worker-routing diagnostics for an RLlib run."""
    worker_index_offset = 0 if spec.run.topology.create_local_worker else 1
    setup = {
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


def build_rllib_ppo_config(
    spec: PpoTrainingSpec,
    trial_dir: str,
    *,
    resolve_env_spaces: bool = True,
    artifact_dir=None,
    infer_partition_count=None,
    build_worker_event_plan_if_needed=None,
):
    """Build one RLlib PPO config object from the structured training spec."""
    if artifact_dir is None or infer_partition_count is None or build_worker_event_plan_if_needed is None:
        from .rllib_runtime import artifact_dir as _artifact_dir
        from .rllib_runtime import _build_worker_event_plan_if_needed as _build_worker_event_plan_if_needed
        from .rllib_runtime import _infer_partition_count as _infer_partition_count

        artifact_dir = artifact_dir or _artifact_dir
        infer_partition_count = infer_partition_count or _infer_partition_count
        build_worker_event_plan_if_needed = (
            build_worker_event_plan_if_needed or _build_worker_event_plan_if_needed
        )
    validate_rllib_ppo_spec(spec, infer_partition_count=infer_partition_count)
    ensure_env_registered(spec.env_name)

    from ray.rllib.algorithms.ppo import PPOConfig

    train_env_config, eval_env_config = _build_train_and_eval_env_config(
        spec,
        trial_dir,
        artifact_dir=artifact_dir,
        infer_partition_count=infer_partition_count,
        build_worker_event_plan_if_needed=build_worker_event_plan_if_needed,
    )
    model_config = _build_model_config(spec)

    algo_config = (
        PPOConfig()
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
        .training(
            train_batch_size_per_learner=int(spec.run.train_batch_size_per_learner),
            minibatch_size=int(spec.minibatch_size),
            num_epochs=int(spec.num_epochs),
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

    if resolve_env_spaces and not spec.multi_agent_config:
        from ray.rllib.algorithms.ppo.torch.default_ppo_torch_rl_module import DefaultPPOTorchRLModule
        from ray.rllib.core.rl_module.rl_module import RLModuleSpec

        temp_env = build_env_instance(
            spec.env_name,
            prepare_env_config_for_worker(
                {
                    **train_env_config,
                    "worker_index": 0,
                    "vector_index": 0,
                }
            ),
        )
        try:
            rl_module_spec = RLModuleSpec(
                module_class=DefaultPPOTorchRLModule,
                observation_space=temp_env.observation_space,
                action_space=temp_env.action_space,
                model_config=model_config,
            )
        finally:
            temp_env.close()
        algo_config = algo_config.rl_module(
            rl_module_spec=rl_module_spec,
            model_config=model_config,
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


def build_rllib_ppo_algo(
    spec: PpoTrainingSpec,
    trial_dir: str,
    *,
    artifact_dir=None,
    infer_partition_count=None,
    build_worker_event_plan_if_needed=None,
):
    """Build one RLlib PPO algorithm from the structured training spec."""
    algo_config = build_rllib_ppo_config(
        spec,
        trial_dir,
        artifact_dir=artifact_dir,
        infer_partition_count=infer_partition_count,
        build_worker_event_plan_if_needed=build_worker_event_plan_if_needed,
    )
    return algo_config.build_algo()


def build_tune_resource_request(
    spec: PpoTrainingSpec,
    *,
    artifact_dir=None,
    infer_partition_count=None,
    build_worker_event_plan_if_needed=None,
):
    """Build the Tune resource request using RLlib's native placement-group logic."""
    from ray.rllib.algorithms.ppo import PPO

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
    algo_config = build_rllib_ppo_config(
        spec,
        placeholder_trial_dir,
        resolve_env_spaces=False,
        artifact_dir=artifact_dir,
        infer_partition_count=infer_partition_count,
        build_worker_event_plan_if_needed=build_worker_event_plan_if_needed,
    )
    return PPO.default_resource_request(algo_config)


def _cfg_value(cfg: Any, key: str, default: Any = None) -> Any:
    if hasattr(cfg, key):
        return getattr(cfg, key)
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    try:
        return cfg[key]
    except Exception:
        return default


def _resolve_derived_train_batch_size(
    training_spec: TrainingSpec,
    *,
    metadata: Mapping[str, Any],
) -> int:
    del metadata
    return resolve_train_batch_size_per_learner(training_spec)


def _build_model_config(spec: PpoTrainingSpec):
    from ray.rllib.core.rl_module.default_model_config import DefaultModelConfig

    return DefaultModelConfig(
        fcnet_hiddens=list(spec.network_hidden_layers),
        fcnet_activation=spec.network_activation,
    )


def _build_train_and_eval_env_config(
    spec: PpoTrainingSpec,
    trial_dir: str,
    *,
    artifact_dir=None,
    infer_partition_count=None,
    build_worker_event_plan_if_needed=None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if artifact_dir is None or infer_partition_count is None or build_worker_event_plan_if_needed is None:
        from .rllib_runtime import artifact_dir as _artifact_dir
        from .rllib_runtime import build_phase_env_runtime_defaults as _build_phase_env_runtime_defaults
        from .rllib_runtime import _build_worker_event_plan_if_needed as _build_worker_event_plan_if_needed
        from .rllib_runtime import _infer_partition_count as _infer_partition_count

        artifact_dir = artifact_dir or _artifact_dir
        build_phase_env_runtime_defaults = _build_phase_env_runtime_defaults
        infer_partition_count = infer_partition_count or _infer_partition_count
        build_worker_event_plan_if_needed = (
            build_worker_event_plan_if_needed or _build_worker_event_plan_if_needed
        )
    else:
        from .rllib_runtime import build_phase_env_runtime_defaults
    train_env_config = dict(spec.env_config)
    train_env_config.update(
        {
            "episode_artifact_mode": spec.train_episode_artifact_mode,
            "full_artifacts_every_n_episodes": spec.full_artifacts_every_n_episodes,
            **build_phase_env_runtime_defaults(
                trial_dir=trial_dir,
                phase="train",
                artifact_dir_fn=artifact_dir,
            ),
        }
    )
    eval_env_config = dict(spec.env_config)
    eval_env_config.update(
        {
            "episode_artifact_mode": spec.eval_episode_artifact_mode,
            "full_artifacts_every_n_episodes": spec.full_artifacts_every_n_episodes,
            **build_phase_env_runtime_defaults(
                trial_dir=trial_dir,
                phase="eval",
                artifact_dir_fn=artifact_dir,
            ),
        }
    )
    train_worker_event_plan = build_worker_event_plan_if_needed(
        spec.run.partition_event_configs,
        num_partitions=int(spec.run.context.num_partitions),
        num_workers=int(spec.run.topology.total_rollout_workers),
        worker_index_offset=0 if spec.run.topology.create_local_worker else 1,
    )
    if train_worker_event_plan is not None:
        train_env_config["_worker_event_plan"] = train_worker_event_plan
    eval_partition_event_configs = (
        spec.evaluation_partition_event_configs
        if spec.evaluation_partition_event_configs
        else spec.run.partition_event_configs
    )
    eval_num_env_runners = int(spec.evaluation_num_env_runners)
    eval_worker_event_plan = build_worker_event_plan_if_needed(
        eval_partition_event_configs,
        num_partitions=infer_partition_count(eval_partition_event_configs),
        num_workers=eval_num_env_runners if eval_num_env_runners > 0 else 1,
        worker_index_offset=1 if eval_num_env_runners > 0 else 0,
    )
    if eval_worker_event_plan is not None:
        eval_env_config["_worker_event_plan"] = eval_worker_event_plan
    return train_env_config, eval_env_config


def _apply_env_runner_topology(
    algo_config,
    topology: DistributedTopology,
    *,
    flatten_observations: bool = True,
):
    env_runner_kwargs = {
        "num_env_runners": int(topology.num_remote_workers),
        "num_envs_per_env_runner": 1,
        "create_local_env_runner": bool(topology.create_local_worker),
        "create_env_on_local_worker": bool(topology.create_local_worker),
    }
    if flatten_observations:
        from ray.rllib.connectors.env_to_module import FlattenObservations

        def _build_flatten_connector(env=None, spaces=None, device=None):
            if spaces is not None:
                obs_space, act_space = spaces.get("__env__", (None, None))
            else:
                obs_space, act_space = (None, None)
            if obs_space is None or act_space is None:
                obs_space = env.observation_space
                act_space = env.action_space
            return FlattenObservations(
                input_observation_space=obs_space,
                input_action_space=act_space,
                device=device,
            )

        env_runner_kwargs["env_to_module_connector"] = _build_flatten_connector

    return algo_config.env_runners(**env_runner_kwargs)


def _apply_env_runner_overrides(algo_config, overrides: Mapping[str, Any]):
    if not overrides:
        return algo_config
    override_dict = dict(overrides)
    fault_tolerance_keys = {
        "restart_failed_env_runners",
        "ignore_env_runner_failures",
        "max_num_env_runner_restarts",
        "delay_between_env_runner_restarts_s",
        "restart_failed_sub_environments",
        "num_consecutive_env_runner_failures_tolerance",
        "env_runner_health_probe_timeout_s",
        "env_runner_restore_timeout_s",
    }
    fault_tolerance_overrides = {
        key: override_dict.pop(key)
        for key in tuple(override_dict.keys())
        if key in fault_tolerance_keys
    }
    if fault_tolerance_overrides:
        algo_config = algo_config.fault_tolerance(**fault_tolerance_overrides)
    if not override_dict:
        return algo_config
    return algo_config.env_runners(**override_dict)


def _is_multi_agent_env_name(env_name: str) -> bool:
    return env_name in {"swmm_multi_agent", "swmm_multi_agent_gym"}


def build_runtime_param_space(spec: PpoTrainingSpec) -> Mapping[str, Any]:
    """Return PPO-specific Tune param-space fields."""
    return {
        "algorithm": "RLlib PPO",
        "minibatch_size": spec.minibatch_size,
        "num_epochs": spec.num_epochs,
        "network_hidden_layers": list(spec.network_hidden_layers),
        "network_activation": spec.network_activation,
    }


def build_runtime_manifest_fields(spec: PpoTrainingSpec) -> Mapping[str, Any]:
    """Return PPO-specific run-manifest fields."""
    return {
        "framework": spec.run.framework,
        "model_hidden_layers": spec.network_hidden_layers,
        "model_activation": spec.network_activation,
        "model_details": {
            "policy_network": {
                "hidden_layers": list(spec.network_hidden_layers),
                "activation": spec.network_activation,
            }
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
            "minibatch_size": spec.minibatch_size,
            "num_epochs": spec.num_epochs,
            "evaluation_interval": spec.evaluation_interval,
            "checkpoint_frequency": spec.checkpoint_frequency,
        },
    }


PPO_RUNTIME_ADAPTER = RllibRuntimeAdapter(
    runtime_adapter_key="ppo",
    algorithm_label="RLlib PPO",
    run_type="rllib_ppo",
    validate_spec=validate_rllib_ppo_spec,
    build_algo=build_rllib_ppo_algo,
    build_resource_request=build_tune_resource_request,
    curated_metric_keys=curated_rllib_metric_keys,
    build_param_space=build_runtime_param_space,
    build_manifest_fields=build_runtime_manifest_fields,
    preview_printer=print_rllib_training_preview,
)


__all__ = [
    "PPO_RUNTIME_ADAPTER",
    "PpoTrainingSpec",
    "build_env_instance",
    "build_rllib_ppo_algo",
    "build_rllib_ppo_config",
    "build_tune_resource_request",
    "curated_rllib_metric_keys",
    "ensure_env_registered",
    "prepare_env_config_for_worker",
    "preview_decoded_action",
    "build_runtime_manifest_fields",
    "build_runtime_param_space",
    "print_rllib_training_preview",
    "validate_rllib_ppo_spec",
]
