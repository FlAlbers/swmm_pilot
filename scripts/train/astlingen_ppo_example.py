"""Train one PPO policy for the Astlingen single-agent control scenario.

This script is the main happy-path training entrypoint for the Astlingen
single-agent benchmark in `swmm_pilot`.

Workflow shape:
1. select train/eval storm events from the Astlingen event catalog
2. load the Astlingen scenario preset from `swmm_pilot.scenarios.astlingen`
3. override only the experiment-specific pieces defined here
   - control interval
   - reward shaping
4. assemble a framework-facing `TrainingSpec`
5. run the generic RLlib PPO training entrypoint
6. write the default post-training report for the run

The intended usage is:
- use `astlingen.py` as the source of default scenario behavior
- use this script to configure PPO training and explicit experimenting
- copy this script when creating a nearby training variant, instead of
  rebuilding scenario logic from scratch
"""

# Imports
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
from swmm_pilot import signal
from swmm_pilot.reporting import ReportBlockSpec
from swmm_pilot.scenario_tools import CatalogEventSelection, prepare_catalog_events
from swmm_pilot.scenarios.astlingen import (
    ASTLINGEN_EVENT_CATALOG_RELATIVE_PATH,
    build_astlingen_default_cso_reward,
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
    PpoConfig,
    RunConfig,
    SamplingConfig,
    TrackingConfig,
    TrainingSpec,
    add_tune_training_args,
    resolve_tune_cli_launch_plan,
    run_training_entrypoint,
    validate_tune_training_args,
)

# Surpress Ray deprecation warnings
try:
    from ray.util.annotations import RayDeprecationWarning
    warnings.filterwarnings("ignore", category=RayDeprecationWarning)
except Exception:
    pass

# 1. Set the output root for all runs launched from this script. By default, this is a "runs" folder inside the repository folder. 
SHARED_ROOT_ENV_VAR = "SWMM_PILOT_SHARED_ROOT"
SHARED_ROOT = Path(os.environ.get(SHARED_ROOT_ENV_VAR, str(REPO_ROOT))).resolve()
OUTPUT_ROOT = (SHARED_ROOT / "runs").resolve()

# 2. Run identity: these define the experiment and run naming in mlflow and the file system.
EXPERIMENT_ID = "Astlingen_PPO"
RUN_PURPOSE = "ppo"
RUN_VARIANT = "5m_g995_lowactpen"

# 3. Scenario source: which model and catalog back this run. 
# If you don't have an event catalog you can create one for your scenario with the helpers in `swmm_pilot.scenario_tools.catalog`.
EVENT_CATALOG_RELATIVE_PATH = ASTLINGEN_EVENT_CATALOG_RELATIVE_PATH

# 4. Event selection: these knobs decide which catalog events become train/eval episodes.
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

# Optional: use explicit events instead of catalog selection:
# from swmm_pilot.scenario_tools import ScenarioEvent, build_event_specs_from_events
# train_events = build_event_specs_from_events(
#     (
#         ScenarioEvent(event_id="train_manual_001", start="2000-08-11T03:00:00",
#             end="2000-08-11T09:00:00", lead_hours=6.0, tail_hours=12.0),
#         ScenarioEvent(event_id="train_manual_002", start="2000-09-16T01:00:00",
#             end="2000-09-16T08:00:00", lead_hours=6.0, tail_hours=12.0),
#     ),
#     prefix="train",
#     base_input_file=base_input_file,
# )
# eval_events = build_event_specs_from_events(
#     (
#         ScenarioEvent(event_id="eval_manual_001", start="2000-10-28T04:00:00",
#             end="2000-10-28T10:00:00", lead_hours=6.0, tail_hours=12.0),
#     ),
#     prefix="eval",
#     base_input_file=base_input_file,
# )
# Replace `_prepare_event_split(...)` output with those two lists.


# 5. Scenario runtime: override scenario defaults only when this experiment needs it.
# Default in Astlingen is 60s. Using 300s usually gives smoother control and
# fewer environment steps per episode.
CONTROL_INTERVAL_OVERRIDE_SEC = 300

# 6. Reward override: keep baseline reward semantics in the scenario module and
# put PPO-specific shaping here.
# Use a larger scale so reward magnitudes are easier for PPO to optimize.
TASK_REWARD_SCALE = 1000
# A small penalty on action changes can help reduce control chatter, especially with longer control intervals. 
# Tune this weight down to reduce the penalty's influence, or up to encourage even smoother control.
ACTION_DELTA_PENALTY_WEIGHT = 0.001
PRIMARY_REPORT_METRIC = "val/metric/cso_volume"

# 7. Core PPO training knobs: these are the first training parameters to tune.
# Training iterations determine how often the training loop goes through the full dataset of train events.
TRAINING_ITERATIONS = 40
# The NUM_REMOTE_WORKERS determines how many parallel environment simulations PPO uses for data collection during training. 
# More workers can speed up training but also increase resource usage. Tune this based on your machine and the episode length of your scenario.
NUM_REMOTE_WORKERS = 10
# PPO-specific algorithm parameters: learning rate, discount factor, minibatch size, epochs per iteration, network architecture, and which metric to use for validation evaluation.
ALGORITHM = PpoConfig(
    learning_rate=1e-3,
    gamma=0.995,
    minibatch_size=512,
    num_epochs=5,
    network_hidden_layers=(128, 128),
    network_activation="relu",
)
METRIC_TRACKING = MetricTrackingConfig(
    event_metric_info_keys=("cso_volume",),
)
# Sampling full episodes during training
SAMPLING = SamplingConfig(
    preserve_episodes=True,
    sample_timeout_s=300.0,
)

# 8. Evaluation every 5 iterations
EVALUATION = EvaluationConfig(interval=5)

# 9. Checkpoint every 5 iterations and keep the 3 most recent plus the final.
CHECKPOINTING = CheckpointConfig(
    frequency=5,
    num_to_keep=3,
    at_end=True,
)

# 10. Episode artifact configuration for both training and evaluation episodes.
# `none`: no per-episode artifact persistence.
# `summary`: write summary CSV artifacts every episode and optionally sample full artifacts every N episodes.
# `full`: write full artifacts (`.csv`, `.npz`, `.out`, `.rpt`, copied `.inp`) every episode.
EPISODE_ARTIFACTS = EpisodeArtifactConfig(
    train_episode_artifact_mode="none",
    eval_episode_artifact_mode="full",
)

# 11. MLflow tracking config: using a local SQLite file-based store by default, but override with MLFLOW_TRACKING_URI env var if you want to use a different backend.
DEFAULT_MLFLOW_TRACKING_URI = default_mlflow_tracking_uri(SHARED_ROOT)
TRACKING = TrackingConfig(
    tracking_uri=os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_MLFLOW_TRACKING_URI),
    tracking_experiment=EXPERIMENT_ID,
)


# Optional Astlingen scenario overrides:
# You can customize scenario observation spec, control specs, metrics, and metric reward here.
# The scenario builder will fill in any missing pieces with the defaults defined in src/swmm_pilot/scenarios/astlingen.py, so you can override just what you need for your experiment.
# from swmm_pilot import control, signal
# from swmm_pilot.scenario_tools import compose_observation_spec
# from swmm_pilot.scenarios.astlingen import (
#     build_astlingen_rain_gage_observation_spec,
#     build_astlingen_training_observation_spec,
# )
# custom_observation_spec = compose_observation_spec(
#     build_astlingen_training_observation_spec(),
#     exclude_prefixes=("system.rainfall",),
#     include=(
#         signal.node("T1").depth,
#         signal.node("T6").depth,
#         signal.link("V2").current_setting,
#         signal.link("V3").current_setting,
#         *build_astlingen_rain_gage_observation_spec(("RG1", "RG2")),
#         signal.system().time_sin,
#         signal.system().time_cos,
#     ),
# )
# custom_control_specs = (
#     control.orifice("V2").discrete(0.1075, 0.2366, 1.0),
#     control.orifice("V3").discrete(0.3159, 0.6508, 1.0),
# )
# Then pass either `observation_spec=custom_observation_spec` or
# `control_specs=custom_control_specs`
# into `build_astlingen_scenario(...)`.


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


def _build_custom_metric_reward():
    """Return this script's PPO-specific metric reward."""
    return build_astlingen_default_cso_reward(
        reward_scale=TASK_REWARD_SCALE,
        action_delta_weight=ACTION_DELTA_PENALTY_WEIGHT,
    )

CUSTOM_CSO_VOLUME_METRIC = signal.compose(
    name="cso_volume",
    signals=(
        signal.node("T1").flooding_volume,
        signal.node("T2").flooding_volume,
        signal.node("T3").flooding_volume,
        signal.node("T4").flooding_volume,
        signal.node("T5").flooding_volume,
        signal.node("T6").flooding_volume,
        signal.node("CSO7").flooding_volume,
        signal.node("CSO8").flooding_volume,
        signal.node("CSO9").flooding_volume,
        signal.node("CSO10").flooding_volume,
    ),
    input_temporal="cumulative",
    time_transform="delta",
    aggregation="sum",
    negative_handling="clamp_zero",
    unit="m3",
    description="Astlingen surrogate CSO volume from flooding volume at CSO-tagged nodes.",
).track_as_metric()

CUSTOM_WWTP_VOLUME_METRIC = signal.compose(
    name="wwtp_volume",
    signals=(signal.node("Out_to_WWTP").total_inflow,),
    input_temporal="rate",
    time_transform="integral",
    aggregation="sum",
    negative_handling="clamp_zero",
    unit="m3",
    description="Astlingen wastewater-treatment-plant inflow volume from the Out_to_WWTP outfall node.",
).track_as_metric()

CUSTOM_FLOOD_VOLUME_METRIC = signal.compose(
    name="flood_volume",
    signals=(
        signal.node("J1").flooding_volume,
        signal.node("J2").flooding_volume,
        signal.node("J3").flooding_volume,
        signal.node("J4").flooding_volume,
        signal.node("J5").flooding_volume,
        signal.node("J6").flooding_volume,
        signal.node("J7").flooding_volume,
        signal.node("J8").flooding_volume,
        signal.node("J9").flooding_volume,
        signal.node("J10").flooding_volume,
        signal.node("J11").flooding_volume,
        signal.node("J12").flooding_volume,
        signal.node("J13").flooding_volume,
        signal.node("J14").flooding_volume,
        signal.node("J15").flooding_volume,
        signal.node("J16").flooding_volume,
        signal.node("J17").flooding_volume,
        signal.node("J18").flooding_volume,
        signal.node("J19").flooding_volume,
        signal.node("Out_to_WWTP").flooding_volume,
    ),
    input_temporal="cumulative",
    time_transform="delta",
    aggregation="sum",
    negative_handling="clamp_zero",
    unit="m3",
    description="Astlingen flood volume outside the surrogate CSO node set.",
).track_as_metric()

CUSTOM_METRICS = (
    CUSTOM_CSO_VOLUME_METRIC,
    CUSTOM_WWTP_VOLUME_METRIC,
    CUSTOM_FLOOD_VOLUME_METRIC,
)


def _build_topology() -> DistributedTopology:
    """Return the default rollout topology for this training script."""
    return DistributedTopology.remote_only(NUM_REMOTE_WORKERS)


def _build_report_reward_terms() -> list[str]:
    """Return concise reward-term notes for the generated report."""
    return [
        "Base reward tracks negative CSO-volume delta over the configured Astlingen CSO nodes.",
        f"Reward scale = {TASK_REWARD_SCALE}.",
        f"Action-change penalty weight = {ACTION_DELTA_PENALTY_WEIGHT}.",
        "Reward implementation: reward.weighted_step_penalty over cso_volume.",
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


# Main framework-facing authoring surface for this scenario-specific workflow.
def build_training_spec(
    *,
    run_id: str | None = None,
    training_iterations: int | None = None,
) -> TrainingSpec:
    base_input_file = resolve_astlingen_runtime_input(shared_root=SHARED_ROOT)

    # Event split.
    train_events, eval_events, event_metadata = _prepare_event_split(base_input_file=base_input_file)

    # Scenario preset plus explicit experiment override.
    default_metrics = CUSTOM_METRICS
    custom_metric_reward = _build_custom_metric_reward()

    # Scenario assembly.
    scenario = build_astlingen_scenario(
        shared_root=SHARED_ROOT,
        train_events=train_events,
        eval_events=eval_events,
        base_input_file=base_input_file,
        metrics=default_metrics,
        control_interval_sec=CONTROL_INTERVAL_OVERRIDE_SEC,
        reward_scale=TASK_REWARD_SCALE,
        metric_reward=custom_metric_reward,
        metadata={
            **event_metadata,
            "description": "Astlingen PPO with rainfall events > 5mm from 2000",
            "metric_names": tuple(metric_spec.name for metric_spec in default_metrics),
            "custom_metric_reward_type": type(custom_metric_reward).__name__,
            "report_reward_terms": _build_report_reward_terms(),
        },
    )

    # Training contract.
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
    )

    # Run through the generic training entrypoint and keep only Astlingen-specific preview extras here.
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
            "control_interval_sec": CONTROL_INTERVAL_OVERRIDE_SEC,
            "include_time_sin": True,
            "include_time_cos": True,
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

    # Emit one compact result line for manual runs and batch logs.
    print_result(
        "Astlingen_PPO_MVP",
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
