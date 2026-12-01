"""Train one PPO policy per Astlingen actuator in the multi-agent setup.

This script is the main happy-path training entrypoint for the Astlingen
multi-agent benchmark in `swmm_pilot`.

Workflow shape:
1. select train/eval storm events from the Astlingen event catalog
2. load the Astlingen multi-agent scenario preset from
   `swmm_pilot.scenarios.astlingen_multi_agent`
3. override only the experiment-specific pieces defined here
   - control interval
   - PPO sizing
   - RLlib multi-agent policy wiring
4. assemble a framework-facing `TrainingSpec`
5. run the generic RLlib PPO training entrypoint
6. write the default post-training report for the run

The intended usage is:
- use `astlingen.py` and `astlingen_multi_agent.py` as the source of default
  scenario behavior
- use this script to configure PPO training and explicit experimenting
- copy this script when creating a nearby multi-agent training variant, instead
  of rebuilding scenario logic from scratch
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (REPO_ROOT, REPO_ROOT / "src"):
    _path_str = str(_path)
    if _path_str not in sys.path:
        sys.path.insert(0, _path_str)

from scripts.smoke_tests._shared import print_result
from swmm_pilot.env.swmm_multi_agent_gym import SwmmMultiAgentGym
from swmm_pilot.reporting import ReportBlockSpec
from swmm_pilot.scenario_tools import CatalogEventSelection, prepare_catalog_events
from swmm_pilot.scenario_tools.events import max_control_steps_per_event
from swmm_pilot.scenarios.astlingen import (
    ASTLINGEN_EVENT_CATALOG_RELATIVE_PATH,
    build_astlingen_default_cso_reward,
    build_astlingen_metrics,
    resolve_astlingen_runtime_input,
)
from swmm_pilot.scenarios.astlingen_multi_agent import build_astlingen_multi_agent_scenario
from swmm_pilot.training import (
    build_common_training_result_fields,
    CheckpointConfig,
    default_mlflow_tracking_uri,
    DistributedTopology,
    EpisodeArtifactConfig,
    EvaluationConfig,
    MetricTrackingConfig,
    maybe_write_training_report,
    PpoConfig,
    RllibBackendConfig,
    RunConfig,
    SamplingConfig,
    TrackingConfig,
    TrainingSpec,
    add_tune_training_args,
    resolve_tune_cli_launch_plan,
    run_training_entrypoint,
    validate_tune_training_args,
)

#try:
#    from ray.util.annotations import RayDeprecationWarning
#
#    warnings.filterwarnings("ignore", category=RayDeprecationWarning)
#except Exception:
#    pass


# 1. Set the output root for all runs launched from this script. By default,
# this is a "runs" folder inside the repository folder.
SHARED_ROOT_ENV_VAR = "SWMM_PILOT_SHARED_ROOT"
SHARED_ROOT = Path(os.environ.get(SHARED_ROOT_ENV_VAR, str(REPO_ROOT))).resolve()
OUTPUT_ROOT = (SHARED_ROOT / "runs").resolve()

# 2. Run identity: these define the experiment and run naming in mlflow and
# the file system.
EXPERIMENT_ID = "Astlingen_MA_PPO"
RUN_PURPOSE = "ma_ppo"
RUN_VARIANT = "4v_3a"

# 3. Scenario source: which model and catalog back this run.
EVENT_CATALOG_RELATIVE_PATH = ASTLINGEN_EVENT_CATALOG_RELATIVE_PATH

# 4. Event selection: these knobs decide which catalog events become train/eval
# episodes.
EVENT_CATALOG = CatalogEventSelection(
    catalog_path=EVENT_CATALOG_RELATIVE_PATH,
    years=(2000,),
    months=None,
    min_avg_depth_mm=5.0,
    max_avg_depth_mm=None,
    min_peak_intensity_mm_per_hour=None,
    max_peak_intensity_mm_per_hour=None,
    sample_count=None,
    validation_split_fraction=0.1,
    event_split_seed=42,
)

# 5. Scenario runtime: use 300 s control steps for the multi-agent setup.
CONTROL_INTERVAL_OVERRIDE_SEC = 300

# 6. Reward override: keep the shared team reward semantics, but use the new
# metric-based reward builder so PPO can also penalize action changes.
TASK_REWARD_SCALE = 1000.0
ACTION_DELTA_PENALTY_WEIGHT = 0.001

# 7. Core PPO training knobs: these are the first parameters to tune.
TRAINING_ITERATIONS = 40
NUM_REMOTE_WORKERS = 10
ALGORITHM = PpoConfig(
    learning_rate=1e-4,
    gamma=0.98,
    minibatch_size=256,
    num_epochs=5,
    network_hidden_layers=(128, 128),
    network_activation="relu",
)
METRIC_TRACKING = MetricTrackingConfig(
    event_metric_info_keys=("cso_volume",),
)
SAMPLING = SamplingConfig(
    preserve_episodes=True,
    sample_timeout_s=300.0,
)

# 8. Evaluation every 5 iterations. Leave duration unset so the PPO compiler
# derives one evaluation episode per configured eval event, matching the
# single-agent script behavior. Keep evaluation sequential with respect to
# training by default; parallel eval remains an advanced opt-in RLlib override
# via the CLI flag below.
EVALUATION_INTERVAL = 5
EVALUATION = EvaluationConfig(interval=EVALUATION_INTERVAL)

# 9. Checkpoint every 5 iterations and keep the 3 most recent plus the final.
CHECKPOINTING = CheckpointConfig(
    frequency=5,
    num_to_keep=3,
    at_end=True,
)

# 10. Logging config for both training and evaluation episodes.
EPISODE_ARTIFACTS = EpisodeArtifactConfig(
    train_episode_artifact_mode="none",
    eval_episode_artifact_mode="full",
)

# 11. MLflow tracking config.
DEFAULT_MLFLOW_TRACKING_URI = default_mlflow_tracking_uri(SHARED_ROOT)
TRACKING = TrackingConfig(
    tracking_uri=os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_MLFLOW_TRACKING_URI),
    tracking_experiment=EXPERIMENT_ID,
)


def _prepare_event_split(
    *,
    base_input_file: Path,
):
    """Return explicit train/eval events plus metadata for one catalog selection."""
    train_events, eval_events, event_metadata = prepare_catalog_events(
        shared_root=SHARED_ROOT,
        selection=EVENT_CATALOG,
        base_input_file=base_input_file,
        default_catalog_path=ASTLINGEN_EVENT_CATALOG_RELATIVE_PATH,
    )
    return train_events, eval_events, event_metadata


def _policy_mapping_fn(agent_id: str, episode: Any, **kwargs: Any) -> str:
    """Map each Astlingen actuator agent to its own PPO policy."""
    del episode, kwargs
    return str(agent_id)


def _build_multi_agent_config(env_config: dict[str, Any]) -> dict[str, Any]:
    """Build explicit per-agent RLlib PolicySpec objects from the env contract."""
    from ray.rllib.policy.policy import PolicySpec

    env = SwmmMultiAgentGym(**env_config)
    try:
        return {
            "policies": {
                agent_id: PolicySpec(
                    observation_space=env.get_observation_space(agent_id),
                    action_space=env.get_action_space(agent_id),
                )
                for agent_id in env.possible_agents
            },
            "policy_mapping_fn": _policy_mapping_fn,
            "policies_to_train": tuple(env.possible_agents),
            "count_steps_by": "env_steps",
        }
    finally:
        env.close()


def _build_topology(num_remote_workers: int | None = None) -> DistributedTopology:
    """Return the default rollout topology for this training script."""
    requested = int(NUM_REMOTE_WORKERS) if num_remote_workers is None else int(num_remote_workers)
    return DistributedTopology.remote_only(max(1, requested))


def _build_custom_metric_reward():
    """Return this script's PPO-specific shared metric reward."""
    return build_astlingen_default_cso_reward(
        reward_scale=TASK_REWARD_SCALE,
        action_delta_weight=ACTION_DELTA_PENALTY_WEIGHT,
    )


def _build_report_reward_terms() -> list[str]:
    """Return concise reward-term notes for the generated report."""
    return [
        "Base reward tracks negative CSO-volume delta over the configured Astlingen CSO nodes.",
        f"Reward scale = {TASK_REWARD_SCALE}.",
        f"Action-change penalty weight = {ACTION_DELTA_PENALTY_WEIGHT}.",
        "Reward implementation: reward.weighted_step_penalty over cso_volume.",
        "Shared team reward is copied to every actuator agent by SwmmMultiAgentGym.",
        "One PPO policy is trained per actuator agent.",
        "This is independent-policy PPO, not a shared-critic MAPPO implementation.",
    ]


def _build_report_blocks(
    *,
    baseline_run: Path | None,
    report_event_ids: tuple[str, ...],
) -> list[ReportBlockSpec]:
    """Return the default report blocks for this training script."""
    blocks = [
        ReportBlockSpec("run_summary"),
        ReportBlockSpec("reward_summary"),
        ReportBlockSpec("checkpoint_ranking"),
    ]
    if baseline_run is not None:
        for event_id in report_event_ids:
            blocks.append(
                ReportBlockSpec(
                    "event_comparison",
                    {"event_id": str(event_id)},
                )
            )
    return blocks


def build_training_spec(
    *,
    run_id: str | None = None,
    training_iterations: int | None = None,
    num_remote_workers: int | None = None,
    evaluation_num_env_runners: int | None = None,
) -> TrainingSpec:
    base_input_file = resolve_astlingen_runtime_input(shared_root=SHARED_ROOT)

    # Event split.
    train_events, eval_events, event_metadata = _prepare_event_split(
        base_input_file=base_input_file
    )

    # Scenario assembly.
    scenario = build_astlingen_multi_agent_scenario(
        shared_root=SHARED_ROOT,
        train_events=train_events,
        eval_events=eval_events,
        base_input_file=base_input_file,
        control_interval_sec=CONTROL_INTERVAL_OVERRIDE_SEC,
        metadata={
            **event_metadata,
            "description": "Astlingen multi-agent PPO with one policy per actuator",
            "report_reward_terms": _build_report_reward_terms(),
        },
    )
    default_metrics = build_astlingen_metrics()
    custom_metric_reward = _build_custom_metric_reward()
    scenario = replace(
        scenario,
        metrics=default_metrics,
        metric_reward=custom_metric_reward,
        metadata={
            **dict(scenario.metadata),
            "metric_names": tuple(metric_spec.name for metric_spec in default_metrics),
            "custom_metric_reward_type": type(custom_metric_reward).__name__,
        },
        env_options={
            key: value
            for key, value in dict(scenario.env_options).items()
            if key != "shared_reward_fn"
        },
    )

    # Training contract.
    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_variant = RUN_VARIANT
    run_id = run_id or f"{RUN_PURPOSE}_{run_variant}_{run_timestamp}"
    training_iterations = int(training_iterations or TRAINING_ITERATIONS)
    if evaluation_num_env_runners is not None and int(evaluation_num_env_runners) < 0:
        raise ValueError("evaluation_num_env_runners must be >= 0 when provided.")
    max_event_steps = max_control_steps_per_event(
        control_interval_sec=CONTROL_INTERVAL_OVERRIDE_SEC,
        events=tuple(scenario.train_events) + tuple(scenario.eval_events),
    )
    evaluation = (
        replace(EVALUATION, num_env_runners=int(evaluation_num_env_runners))
        if scenario.eval_events and evaluation_num_env_runners is not None
        else (EVALUATION if scenario.eval_events else EvaluationConfig(interval=0))
    )
    topology = _build_topology(num_remote_workers)
    run = RunConfig(
        experiment_id=EXPERIMENT_ID,
        run_id=run_id,
        output_root=OUTPUT_ROOT,
    )

    return TrainingSpec(
        scenario=scenario,
        run=run,
        algorithm=replace(
            ALGORITHM,
            train_batch_size_per_learner=topology.num_remote_workers * max_event_steps,
        ),
        topology=topology,
        evaluation=evaluation,
        sampling=SAMPLING,
        episode_artifacts=EPISODE_ARTIFACTS,
        tracking=TRACKING,
        metric_tracking=METRIC_TRACKING,
        checkpointing=CHECKPOINTING,
        rllib=RllibBackendConfig(
            env_name="swmm_multi_agent_gym",
            env_runner={
                "rollout_fragment_length": max_event_steps,
            },
            multi_agent_config=_build_multi_agent_config(scenario.build_env_config()),
        ),
        training_iterations=training_iterations,
        metadata={
            "run_purpose": RUN_PURPOSE,
            "run_variant": run_variant,
            "training_mode": "multi_agent",
            "policy_topology": "one PPO policy per actuator agent",
            "max_event_steps": max_event_steps,
        },
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_tune_training_args(
        parser,
        default_training_iterations=TRAINING_ITERATIONS,
    )
    parser.add_argument(
        "--num-remote-workers",
        type=int,
        default=NUM_REMOTE_WORKERS,
        help=(
            "Number of remote rollout workers. Values above the current train "
            "partition count are capped automatically by the RLlib compilation layer."
        ),
    )
    parser.add_argument(
        "--baseline-run",
        type=Path,
        default=None,
        help="Optional baseline run root used for per-event comparison report blocks.",
    )
    parser.add_argument(
        "--report-event-id",
        action="append",
        default=None,
        help="Optional event id to compare against --baseline-run. Repeat as needed.",
    )
    parser.add_argument(
        "--skip-report",
        action="store_true",
        help="Skip writing the per-run report directory after training completes.",
    )
    parser.add_argument(
        "--evaluation-num-env-runners",
        type=int,
        default=None,
        help=(
            "Optional RLlib evaluation env-runner count override. "
            "Leave unset to keep the script default."
        ),
    )
    args = parser.parse_args()
    validate_tune_training_args(args, parser)
    return args


def main() -> None:
    args = _parse_args()
    cli_launch = resolve_tune_cli_launch_plan(args)
    base_input_file = resolve_astlingen_runtime_input(shared_root=SHARED_ROOT)

    # Build the framework-facing training spec from the scenario and run defaults.
    training_spec = build_training_spec(
        run_id=cli_launch.run_id,
        training_iterations=args.training_iterations,
        num_remote_workers=args.num_remote_workers,
        evaluation_num_env_runners=args.evaluation_num_env_runners,
    )

    # Run through the generic training entrypoint and keep only Astlingen-specific
    # preview extras here.
    spec, results = run_training_entrypoint(
        training_spec,
        restore_path=cli_launch.restore_path,
        resume_errored=args.resume_errored,
        restart_errored=args.restart_errored,
        initial_checkpoint_path=cli_launch.initial_checkpoint_path,
        initial_checkpoint_iteration=cli_launch.initial_checkpoint_iteration,
        preview_label=EXPERIMENT_ID,
        preview_extra={
            "shared_root": str(SHARED_ROOT),
            "base_input_file": str(base_input_file),
            "event_catalog_path": str((SHARED_ROOT / EVENT_CATALOG.catalog_path).resolve()),
            "event_years": EVENT_CATALOG.years,
            "event_months": EVENT_CATALOG.months,
            "min_avg_depth_mm": EVENT_CATALOG.min_avg_depth_mm,
            "max_avg_depth_mm": EVENT_CATALOG.max_avg_depth_mm,
            "min_peak_intensity_mm_per_hour": EVENT_CATALOG.min_peak_intensity_mm_per_hour,
            "max_peak_intensity_mm_per_hour": EVENT_CATALOG.max_peak_intensity_mm_per_hour,
            "sample_count": EVENT_CATALOG.sample_count,
            "validation_split_fraction": EVENT_CATALOG.validation_split_fraction,
            "event_split_seed": EVENT_CATALOG.event_split_seed,
            "simulation_lead_hours": EVENT_CATALOG.simulation_lead_hours,
            "simulation_tail_hours": EVENT_CATALOG.simulation_tail_hours,
            "minibatch_size": ALGORITHM.minibatch_size,
            "num_epochs": ALGORITHM.num_epochs,
            "network_activation": ALGORITHM.network_activation,
            "num_remote_workers": training_spec.topology.num_remote_workers,
            "create_local_worker": training_spec.topology.create_local_worker,
            "evaluation_num_env_runners": training_spec.evaluation.num_env_runners,
            "control_interval_sec": CONTROL_INTERVAL_OVERRIDE_SEC,
            "reward_scale": TASK_REWARD_SCALE,
            "action_delta_penalty_weight": ACTION_DELTA_PENALTY_WEIGHT,
        },
    )
    scenario_metadata = spec.run.context.metadata

    report_path = maybe_write_training_report(
        results,
        skip_report=args.skip_report,
        blocks=_build_report_blocks(
            baseline_run=args.baseline_run,
            report_event_ids=tuple(args.report_event_id or ()),
        ),
        baseline_run=args.baseline_run,
        primary_label=spec.run.context.run_id,
    )

    # Emit one compact result line for manual runs and batch logs.
    print_result(
        "Astlingen_MA_PPO",
        **build_common_training_result_fields(
            spec,
            results,
            report_path=report_path,
            extra={
                "train_events": int(scenario_metadata.get("train_event_count", 0)),
                "eval_events": int(scenario_metadata.get("eval_event_count", 0)),
                "agents": len(scenario_metadata.get("agent_ids", ())),
            },
        ),
    )


if __name__ == "__main__":
    main()
