"""Train one SAC policy for Astlingen with stronger non-CSO flood penalties."""

from __future__ import annotations

import argparse
import os
import sys
import warnings
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (REPO_ROOT, REPO_ROOT / "src"):
    _path_str = str(_path)
    if _path_str not in sys.path:
        sys.path.insert(0, _path_str)

from scripts.smoke_tests._shared import print_result
from swmm_pilot import control
from swmm_pilot.reporting import ReportBlockSpec
from swmm_pilot.scenario_tools import CatalogEventSelection, prepare_catalog_events
from swmm_pilot.scenarios.astlingen import (
    ASTLINGEN_EVENT_CATALOG_RELATIVE_PATH,
    build_astlingen_floodpen_reward,
    build_astlingen_metrics,
    build_astlingen_scenario,
    resolve_astlingen_runtime_input,
)
from swmm_pilot.training import (
    build_common_training_result_fields,
    CheckpointConfig,
    default_mlflow_tracking_uri,
    DistributedTopology,
    EpisodeArtifactConfig,
    EvaluationConfig,
    MetricTrackingConfig,
    maybe_write_training_report,
    RunConfig,
    SacConfig,
    SamplingConfig,
    TrackingConfig,
    TrainingSpec,
    add_tune_training_args,
    resolve_tune_cli_launch_plan,
    run_training_entrypoint,
    validate_tune_training_args,
)

try:
    from ray.util.annotations import RayDeprecationWarning

    warnings.filterwarnings("ignore", category=RayDeprecationWarning)
except Exception:
    pass

SHARED_ROOT_ENV_VAR = "SWMM_PILOT_SHARED_ROOT"
SHARED_ROOT = Path(os.environ.get(SHARED_ROOT_ENV_VAR, str(REPO_ROOT))).resolve()
OUTPUT_ROOT = (SHARED_ROOT / "runs").resolve()

EXPERIMENT_ID = "Astlingen_SAC_floodpen"
RUN_PURPOSE = "sac"
RUN_VARIANT = "5m_g995_continuous_flood2x"

EVENT_CATALOG_RELATIVE_PATH = ASTLINGEN_EVENT_CATALOG_RELATIVE_PATH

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

CONTROL_INTERVAL_OVERRIDE_SEC = 300
TASK_REWARD_SCALE = 1000.0
CSO_DELTA_WEIGHT = 1.0
NON_CSO_FLOOD_DELTA_WEIGHT = 2.0
ACTION_DELTA_PENALTY_WEIGHT = 0.0005
PRIMARY_REPORT_METRIC = "val/metric/flood_volume"
SECONDARY_REPORT_METRIC = "val/metric/cso_volume"
CONTINUOUS_CONTROL_SPECS = (
    control.orifice("V2").continuous(0.1075, 1.0),
    control.orifice("V3").continuous(0.3159, 1.0),
    control.orifice("V4").continuous(0.1894, 1.0),
    control.orifice("V6").continuous(0.1687, 1.0),
)

TRAINING_ITERATIONS = 40
NUM_REMOTE_WORKERS = 4
ALGORITHM = SacConfig(
    actor_learning_rate=1e-4,
    critic_learning_rate=1e-3,
    gamma=0.995,
    actor_hidden_layers=(256, 256),
    critic_hidden_layers=(256, 256),
    actor_hidden_activation="relu",
    critic_hidden_activation="relu",
    tau=0.005,
    num_steps_sampled_before_learning_starts=1000,
    replay_buffer_capacity=100_000,
    training_intensity=1.0,
)
METRIC_TRACKING = MetricTrackingConfig(
    event_metric_info_keys=("cso_volume", "flood_volume"),
)
SAMPLING = SamplingConfig(
    preserve_episodes=True,
    sample_timeout_s=300.0,
)
EVALUATION = EvaluationConfig(interval=5)
CHECKPOINTING = CheckpointConfig(
    frequency=5,
    num_to_keep=3,
    at_end=True,
)
EPISODE_ARTIFACTS = EpisodeArtifactConfig(
    train_episode_artifact_mode="none",
    eval_episode_artifact_mode="full",
)
DEFAULT_MLFLOW_TRACKING_URI = default_mlflow_tracking_uri(SHARED_ROOT)
TRACKING = TrackingConfig(
    tracking_uri=os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_MLFLOW_TRACKING_URI),
    tracking_experiment=EXPERIMENT_ID,
)


def _prepare_event_split(*, base_input_file: Path):
    train_events, eval_events, event_metadata = prepare_catalog_events(
        shared_root=SHARED_ROOT,
        selection=EVENT_CATALOG,
        base_input_file=base_input_file,
        default_catalog_path=ASTLINGEN_EVENT_CATALOG_RELATIVE_PATH,
    )
    return train_events, eval_events, event_metadata


def _build_topology() -> DistributedTopology:
    return DistributedTopology.remote_only(NUM_REMOTE_WORKERS)


def _build_report_reward_terms() -> list[str]:
    return [
        "Base reward tracks negative step-local Astlingen CSO and flood metrics built from node flooding-volume signals.",
        f"CSO delta weight = {CSO_DELTA_WEIGHT}.",
        f"Flood delta weight = {NON_CSO_FLOOD_DELTA_WEIGHT}.",
        f"Reward scale = {TASK_REWARD_SCALE}.",
        f"Action-change penalty weight = {ACTION_DELTA_PENALTY_WEIGHT}.",
        "Reward implementation: reward.weighted_step_penalty over cso_volume and flood_volume.",
        "Control mode: continuous Box actions per orifice.",
    ]


def _build_report_blocks() -> list[ReportBlockSpec]:
    return [
        ReportBlockSpec("run_summary"),
        ReportBlockSpec("reward_summary"),
        ReportBlockSpec("metric_trajectory", {"metric": PRIMARY_REPORT_METRIC}),
        ReportBlockSpec("checkpoint_ranking", {"metric": PRIMARY_REPORT_METRIC}),
        ReportBlockSpec("metric_trajectory", {"metric": SECONDARY_REPORT_METRIC}),
        ReportBlockSpec(
            "eval_event_overview",
            {
                "section_title": "Eval Event Overview: CSO Volume",
                "value_column": "cso_flood_vol",
                "value_label": "CSO Volume [m3]",
                "plot_title": "Cumulative Combined Sewer Overflow",
            },
        ),
        ReportBlockSpec(
            "eval_event_overview",
            {
                "section_title": "Eval Event Overview: Flood Volume",
                "value_column": "non_cso_flood_vol",
                "value_label": "Flood Volume [m3]",
                "plot_title": "Cumulative Flood Volume",
            },
        ),
    ]


def build_training_spec(
    *,
    run_id: str | None = None,
    training_iterations: int | None = None,
) -> TrainingSpec:
    base_input_file = resolve_astlingen_runtime_input(shared_root=SHARED_ROOT)
    train_events, eval_events, event_metadata = _prepare_event_split(base_input_file=base_input_file)

    floodpen_metrics = build_astlingen_metrics()
    custom_metric_reward = build_astlingen_floodpen_reward(
        reward_scale=TASK_REWARD_SCALE,
        cso_weight=CSO_DELTA_WEIGHT,
        flood_weight=NON_CSO_FLOOD_DELTA_WEIGHT,
        action_delta_weight=ACTION_DELTA_PENALTY_WEIGHT,
    )

    scenario = build_astlingen_scenario(
        shared_root=SHARED_ROOT,
        train_events=train_events,
        eval_events=eval_events,
        base_input_file=base_input_file,
        control_specs=CONTINUOUS_CONTROL_SPECS,
        metrics=floodpen_metrics,
        control_interval_sec=CONTROL_INTERVAL_OVERRIDE_SEC,
        reward_scale=TASK_REWARD_SCALE,
        metric_reward=custom_metric_reward,
        metadata={
            **event_metadata,
            "description": "Astlingen SAC with 2:1 non-CSO flood to CSO penalty weighting",
            "action_mode": "continuous",
            "custom_metric_reward_type": type(custom_metric_reward).__name__,
            "metric_names": tuple(metric_spec.name for metric_spec in floodpen_metrics),
            "report_reward_terms": _build_report_reward_terms(),
        },
    )

    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_variant = RUN_VARIANT
    run_id = run_id or f"{RUN_PURPOSE}_{run_variant}_{run_timestamp}"
    training_iterations = int(training_iterations or TRAINING_ITERATIONS)
    run = RunConfig(
        experiment_id=EXPERIMENT_ID,
        run_id=run_id,
        output_root=OUTPUT_ROOT,
    )

    return TrainingSpec(
        scenario=scenario,
        run=run,
        algorithm=ALGORITHM,
        topology=_build_topology(),
        evaluation=(EVALUATION if scenario.eval_events else EvaluationConfig(interval=0)),
        sampling=SAMPLING,
        tracking=TRACKING,
        metric_tracking=METRIC_TRACKING,
        episode_artifacts=EPISODE_ARTIFACTS,
        checkpointing=CHECKPOINTING,
        training_iterations=training_iterations,
        metadata={
            "run_purpose": RUN_PURPOSE,
            "run_variant": run_variant,
        },
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_tune_training_args(
        parser,
        default_training_iterations=TRAINING_ITERATIONS,
    )
    parser.add_argument(
        "--baseline-run",
        type=Path,
        default=None,
        help="Optional baseline run root used for BC comparison report blocks.",
    )
    args = parser.parse_args()
    validate_tune_training_args(args, parser)
    return args


def main() -> None:
    args = _parse_args()
    cli_launch = resolve_tune_cli_launch_plan(args)
    base_input_file = resolve_astlingen_runtime_input(shared_root=SHARED_ROOT)

    training_spec = build_training_spec(
        run_id=cli_launch.run_id,
        training_iterations=args.training_iterations,
    )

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
            "num_remote_workers": training_spec.topology.num_remote_workers,
            "create_local_worker": training_spec.topology.create_local_worker,
            "control_interval_sec": CONTROL_INTERVAL_OVERRIDE_SEC,
            "control_target_mode": "continuous",
            "actor_hidden_layers": ALGORITHM.actor_hidden_layers,
            "critic_hidden_layers": ALGORITHM.critic_hidden_layers,
            "actor_hidden_activation": ALGORITHM.actor_hidden_activation,
            "critic_hidden_activation": ALGORITHM.critic_hidden_activation,
            "actor_learning_rate": ALGORITHM.actor_learning_rate,
            "critic_learning_rate": ALGORITHM.critic_learning_rate,
            "tau": ALGORITHM.tau,
            "replay_buffer_capacity": ALGORITHM.replay_buffer_capacity,
            "cso_delta_weight": CSO_DELTA_WEIGHT,
            "non_cso_flood_delta_weight": NON_CSO_FLOOD_DELTA_WEIGHT,
            "action_delta_penalty_weight": ACTION_DELTA_PENALTY_WEIGHT,
        },
    )
    scenario_metadata = spec.run.context.metadata

    report_path = maybe_write_training_report(
        results,
        skip_report=False,
        blocks=_build_report_blocks(),
        baseline_run=args.baseline_run,
        primary_label=spec.run.context.run_id,
    )

    print_result(
        "Astlingen_SAC_FloodPenalty",
        **build_common_training_result_fields(
            spec,
            results,
            report_path=report_path,
            extra={
                "train_events": int(scenario_metadata.get("train_event_count", 0)),
                "eval_events": int(scenario_metadata.get("eval_event_count", 0)),
            },
        ),
    )


if __name__ == "__main__":
    main()
