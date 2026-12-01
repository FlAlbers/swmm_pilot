"""Train one PPO policy for the Bellinge local storage-basin control task.

This is the first public Bellinge example in `swmm_pilot`.

Workflow shape:
1. read the precomputed Bellinge rainfall event catalog
2. rank year-2009 events by event depth
3. keep the 55 largest events
4. sample 5 of those 55 for evaluation and use the other 50 for training
5. build the Bellinge local-control scenario
6. assemble a framework-facing `TrainingSpec`
7. run generic RLlib PPO training
8. write the default post-training report

The control task follows the Bellinge storage-pipe/basin subsystem described in
Pedersen et al. (2021), with the agent controlling:
- `G71F68Yp1`: return pump from basin to sewer main
- `G71F05R_skylo1`: flushing gate at the upstream overflow structure
"""

from __future__ import annotations

import argparse
import os
import random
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
from swmm_pilot.reporting import ReportBlockSpec
from swmm_pilot.scenario_tools import (
    build_event_specs_from_events,
    load_catalog_payload,
    load_event_catalog,
)
from swmm_pilot.scenarios.bellinge import (
    BELLINGE_EVENT_CATALOG_RELATIVE_PATH,
    BELLINGE_INPUT_RELATIVE_PATH,
    build_bellinge_floodpen_reward,
    build_bellinge_metrics,
    build_bellinge_scenario,
    resolve_bellinge_runtime_input,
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

try:
    from ray.util.annotations import RayDeprecationWarning

    warnings.filterwarnings("ignore", category=RayDeprecationWarning)
except Exception:
    pass


# 1. Shared output root for all runs launched from this script.
SHARED_ROOT_ENV_VAR = "SWMM_PILOT_SHARED_ROOT"
SHARED_ROOT = Path(os.environ.get(SHARED_ROOT_ENV_VAR, str(REPO_ROOT))).resolve()
OUTPUT_ROOT = (SHARED_ROOT / "runs").resolve()

# 2. Run identity.
EXPERIMENT_ID = "Bellinge_PPO_example"
RUN_PURPOSE = "ppo"
RUN_VARIANT = "2009_top55_local_basin_discrete"

# 3. Scenario source files.
BASE_INPUT_RELATIVE_PATH = BELLINGE_INPUT_RELATIVE_PATH
EVENT_CATALOG_RELATIVE_PATH = BELLINGE_EVENT_CATALOG_RELATIVE_PATH

# 4. Explicit event-split request for this first example.
EVENT_YEAR = 2009
TOP_EVENT_COUNT = 15
EVAL_EVENT_COUNT = 5
EVENT_SPLIT_SEED = 42

# 5. Scenario runtime.
# Use 1-minute control to stay aligned with the rainfall data resolution and the
# local rule logic described in the paper.
CONTROL_INTERVAL_OVERRIDE_SEC = 300

# 6. Reward override.
TASK_REWARD_SCALE = 1000.0
ACTION_DELTA_PENALTY_WEIGHT = 0.0005
CSO_WEIGHT = 1.0
FLOOD_WEIGHT = 5.0
PRIMARY_REPORT_METRIC = "val/metric/cso_volume"

# 7. Core PPO training knobs.
TRAINING_ITERATIONS = 40
NUM_REMOTE_WORKERS = 5
ALGORITHM = PpoConfig(
    learning_rate=5e-4,
    gamma=0.995,
    train_batch_size_per_learner=3365,
    minibatch_size=512,
    num_epochs=1,
    network_hidden_layers=(128, 128),
    network_activation="relu",
)
METRIC_TRACKING = MetricTrackingConfig(
    event_metric_info_keys=("cso_volume", "flood_volume", "pumpback_volume"),
    episode_metric_specs=(),
)
SAMPLING = SamplingConfig(
    preserve_episodes=True,
    sample_timeout_s=3000.0,
)
EVALUATION = EvaluationConfig(interval=5)
# Bellinge evaluation episodes are long enough that RLlib's default evaluation
# sample timeout can expire before all 5 eval events finish.
EVALUATION_SAMPLE_TIMEOUT_S = 1800.0
CHECKPOINTING = CheckpointConfig(
    frequency=5,
    num_to_keep=3,
    at_end=True,
)
EPISODE_ARTIFACTS = EpisodeArtifactConfig(
    train_episode_artifact_mode="none",
    eval_episode_artifact_mode="summary",
    full_artifacts_every_n_episodes=1,
)
DEFAULT_MLFLOW_TRACKING_URI = default_mlflow_tracking_uri(SHARED_ROOT)
TRACKING = TrackingConfig(
    tracking_uri=os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_MLFLOW_TRACKING_URI),
    tracking_experiment=EXPERIMENT_ID,
)


def _event_rank_key(entry) -> tuple[float, float, datetime]:
    """Rank larger storms first using catalog depth, then peak intensity."""
    return (
        -float(entry.avg_depth_mm),
        -float(entry.peak_intensity_mm_per_hour),
        entry.rain_start,
    )


def _prepare_event_split(
    *,
    base_input_file: Path,
):
    """Return the requested 50-train / 5-eval split from the top 55 year-2009 events."""
    catalog_path = (SHARED_ROOT / EVENT_CATALOG_RELATIVE_PATH).resolve()
    catalog_payload = load_catalog_payload(catalog_path)
    catalog_entries = load_event_catalog(catalog_path)

    year_entries = [entry for entry in catalog_entries if int(entry.year) == EVENT_YEAR]
    ranked_entries = sorted(year_entries, key=_event_rank_key)
    selected_entries = ranked_entries[:TOP_EVENT_COUNT]
    if len(selected_entries) < TOP_EVENT_COUNT:
        raise ValueError(
            f"Requested top {TOP_EVENT_COUNT} events for year {EVENT_YEAR}, "
            f"but catalog only has {len(selected_entries)} matching events."
        )

    rng = random.Random(EVENT_SPLIT_SEED)
    eval_event_ids = {
        entry.event_id
        for entry in rng.sample(selected_entries, k=EVAL_EVENT_COUNT)
    }
    train_entries = sorted(
        [entry for entry in selected_entries if entry.event_id not in eval_event_ids],
        key=lambda entry: entry.rain_start,
    )
    eval_entries = sorted(
        [entry for entry in selected_entries if entry.event_id in eval_event_ids],
        key=lambda entry: entry.rain_start,
    )

    simulation_lead_hours = float(catalog_payload["default_simulation_lead_hours"])
    simulation_tail_hours = float(catalog_payload["default_simulation_tail_hours"])

    train_events = build_event_specs_from_events(
        tuple(
            entry.as_scenario_event(
                simulation_lead_hours=simulation_lead_hours,
                simulation_tail_hours=simulation_tail_hours,
            )
            for entry in train_entries
        ),
        prefix="train",
        base_input_file=base_input_file,
    )
    eval_events = build_event_specs_from_events(
        tuple(
            entry.as_scenario_event(
                simulation_lead_hours=simulation_lead_hours,
                simulation_tail_hours=simulation_tail_hours,
            )
            for entry in eval_entries
        ),
        prefix="eval",
        base_input_file=base_input_file,
    )

    event_metadata = {
        "event_catalog_path": str(catalog_path),
        "event_selection_year": EVENT_YEAR,
        "event_selection_rank_metric": "avg_depth_mm_desc_then_peak_intensity_desc",
        "selected_top_event_count": TOP_EVENT_COUNT,
        "event_split_seed": EVENT_SPLIT_SEED,
        "train_event_ids": tuple(event.event_id for event in train_events),
        "eval_event_ids": tuple(event.event_id for event in eval_events),
        "train_event_count": len(train_events),
        "eval_event_count": len(eval_events),
        "simulation_lead_hours": simulation_lead_hours,
        "simulation_tail_hours": simulation_tail_hours,
    }
    return train_events, eval_events, event_metadata


def _build_custom_metric_reward():
    """Return this script's PPO-specific metric reward."""
    return build_bellinge_floodpen_reward(
        reward_scale=TASK_REWARD_SCALE,
        cso_weight=CSO_WEIGHT,
        flood_weight=FLOOD_WEIGHT,
        action_delta_weight=ACTION_DELTA_PENALTY_WEIGHT,
    )


def _build_topology() -> DistributedTopology:
    """Return the default rollout topology for this training script."""
    return DistributedTopology.remote_only(NUM_REMOTE_WORKERS)


def _build_report_reward_terms() -> list[str]:
    """Return concise reward-term notes for the generated report."""
    return [
        "Base reward tracks negative CSO-volume delta at the G71F68Y basin overflow outlet.",
        f"CSO weight = {CSO_WEIGHT}.",
        f"Flood weight = {FLOOD_WEIGHT}.",
        f"Reward scale = {TASK_REWARD_SCALE}.",
        f"Action-change penalty weight = {ACTION_DELTA_PENALTY_WEIGHT}.",
        "Reward implementation: reward.weighted_step_penalty over cso_volume and flood_volume.",
        "Control surface: two-point discrete pump G71F68Yp1 plus two-point discrete gate G71F05R_skylo1.",
    ]


def _build_report_blocks() -> list[ReportBlockSpec]:
    """Return the default report blocks for this training script."""
    return [
        ReportBlockSpec("run_summary"),
        ReportBlockSpec("reward_summary"),
        ReportBlockSpec("metric_trajectory", {"metric": PRIMARY_REPORT_METRIC}),
        ReportBlockSpec("checkpoint_ranking", {"metric": PRIMARY_REPORT_METRIC}),
        ReportBlockSpec("eval_event_overview"),
    ]


def build_training_spec(
    *,
    run_id: str | None = None,
    training_iterations: int | None = None,
) -> TrainingSpec:
    """Build framework-facing Bellinge PPO training spec."""
    source_input_file = (SHARED_ROOT / BASE_INPUT_RELATIVE_PATH).resolve()
    runtime_input_file = resolve_bellinge_runtime_input(
        shared_root=SHARED_ROOT,
        base_input_file=source_input_file,
        strip_model_controls=True,
    )
    train_events, eval_events, event_metadata = _prepare_event_split(
        base_input_file=runtime_input_file
    )

    default_metrics = build_bellinge_metrics()
    custom_metric_reward = _build_custom_metric_reward()

    scenario = build_bellinge_scenario(
        shared_root=SHARED_ROOT,
        train_events=train_events,
        eval_events=eval_events,
        base_input_file=source_input_file,
        metrics=default_metrics,
        control_interval_sec=CONTROL_INTERVAL_OVERRIDE_SEC,
        reward_scale=TASK_REWARD_SCALE,
        metric_reward=custom_metric_reward,
        strip_model_controls=True,
        metadata={
            **event_metadata,
            "description": "Bellinge PPO on the local storage-pipe/basin subsystem with top 55 year-2009 rainfall events.",
            "metric_names": tuple(metric_spec.name for metric_spec in default_metrics),
            "custom_metric_reward_type": type(custom_metric_reward).__name__,
            "report_reward_terms": _build_report_reward_terms(),
        },
#        env_options={
#            "profile_step_timing": True,
#            "profile_step_timing_log_every": 100,
#        },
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
        rllib=RllibBackendConfig(
            algo_config={
                "evaluation_sample_timeout_s": EVALUATION_SAMPLE_TIMEOUT_S,
            }
        ),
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
    args = parser.parse_args()
    validate_tune_training_args(args, parser)
    return args


def main() -> None:
    args = _parse_args()
    cli_launch = resolve_tune_cli_launch_plan(args)
    source_input_file = (SHARED_ROOT / BASE_INPUT_RELATIVE_PATH).resolve()
    runtime_input_file = resolve_bellinge_runtime_input(
        shared_root=SHARED_ROOT,
        base_input_file=source_input_file,
        strip_model_controls=True,
    )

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
            "source_input_file": str(source_input_file),
            "runtime_input_file": str(runtime_input_file),
            "event_catalog_path": str((SHARED_ROOT / EVENT_CATALOG_RELATIVE_PATH).resolve()),
            "event_year": EVENT_YEAR,
            "selected_top_event_count": TOP_EVENT_COUNT,
            "eval_event_count": EVAL_EVENT_COUNT,
            "event_split_seed": EVENT_SPLIT_SEED,
            "minibatch_size": ALGORITHM.minibatch_size,
            "num_epochs": ALGORITHM.num_epochs,
            "network_activation": ALGORITHM.network_activation,
            "num_remote_workers": training_spec.topology.num_remote_workers,
            "create_local_worker": training_spec.topology.create_local_worker,
            "control_interval_sec": CONTROL_INTERVAL_OVERRIDE_SEC,
            "action_delta_penalty_weight": ACTION_DELTA_PENALTY_WEIGHT,
        },
    )
    scenario_metadata = spec.run.context.metadata

    report_path = maybe_write_training_report(
        results,
        skip_report=False,
        blocks=_build_report_blocks(),
        primary_label=spec.run.context.run_id,
    )

    print_result(
        "Bellinge_PPO_Example",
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
