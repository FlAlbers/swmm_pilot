"""First local PPO training run for the Astlingen control workflow.

This script is intentionally Python-first:
- fixed local training setup
- deterministic train/eval event split from a seeded shuffle
- event configs for 2-day simulation windows
- PPO through the existing RLlib execution path
"""

from __future__ import annotations

import os
import random
import re
import warnings
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from ray.util.annotations import RayDeprecationWarning

from scripts.smoke_tests._shared import print_result
from swmm_pilot import signal
from swmm_pilot.env.swmm_gym import ControlSpec
from swmm_pilot.orchestration import EventSpec
from swmm_pilot.training import (
    default_mlflow_tracking_uri,
    DistributedTopology,
    TrainingRunContext,
    TrainingRunSpec,
    build_worker_event_plan,
)
from swmm_pilot.training.rllib_algo_ppo import (
    PpoTrainingSpec,
    preview_decoded_action,
)
from swmm_pilot.training.rllib_runtime import build_tuner, fit_tuner_and_raise
from swmm_pilot.legacy_rewards import make_cso_penalty_with_action


warnings.filterwarnings("ignore", category=RayDeprecationWarning)

REPO_ROOT = Path(__file__).resolve().parents[2]
SHARED_ROOT_ENV_VAR = "SWMM_PILOT_SHARED_ROOT"
SHARED_ROOT = Path(os.environ.get(SHARED_ROOT_ENV_VAR, str(REPO_ROOT))).resolve()
BASE_INPUT_FILE = (SHARED_ROOT / "tests/data/astlingen/Astlingen_SWMM.inp").resolve()
OUTPUT_ROOT = (SHARED_ROOT / "runs/ray_results").resolve()
EXPERIMENT_ID = "First_PPO"
RUN_PURPOSE = "ppo"
RUN_VARIANT = "v3v4_9workers_30iter"
RUN_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
RUN_ID = f"{RUN_PURPOSE}_{RUN_VARIANT}_{RUN_TIMESTAMP}"
DEFAULT_MLFLOW_TRACKING_URI = default_mlflow_tracking_uri(SHARED_ROOT)
SPLIT_SEED = 42
TRAIN_FRACTION = 0.9
MAX_EVENT_COUNT = 30
TRAINING_ITERATIONS = 30
EVENT_DURATION_DAYS = 2
TRAIN_BATCH_SIZE_PER_LEARNER = 8192
MINIBATCH_SIZE = 256
NUM_EPOCHS = 10
NUM_REMOTE_WORKERS = 9
CREATE_LOCAL_WORKER = False
RUN_FINAL_EVALUATION = True
EVALUATION_INTERVAL = TRAINING_ITERATIONS if RUN_FINAL_EVALUATION else 0

EVENT_DATES = (
    "04.10.2000",
    "19.08.2000",
    "25.06.2000",
    "25.08.2000",
    "26.07.2000",
    "28.10.2000",
    "08.05.2000",
    "30.05.2000",
    "15.10.2000",
    "06.12.2000",
    "19.10.2000",
    "25.10.2000",
    "21.10.2000",
    "20.07.2000",
    "27.07.2000",
    "02.10.2000",
    "18.07.2000",
    "29.09.2000",
    "23.12.2000",
    "11.10.2000",
    "15.02.2000",
    "01.10.2000",
    "30.06.2000",
    "22.07.2000",
    "15.01.2000",
    "29.10.2000",
    "20.04.2000",
    "29.07.2000",
    "17.04.2000",
    "18.11.2000",
    "10.05.2000",
    "04.12.2000",
    "01.03.2000",
    "19.03.2000",
    "04.09.2000",
    "27.09.2000",
    "30.05.2000",
    "27.10.2000",
    "25.07.2000",
    "23.12.2000",
    "10.04.2000",
    "30.10.2000",
    "18.04.2000",
    "27.01.2000",
    "17.07.2000",
    "01.06.2000",
    "24.01.2000",
    "22.04.2000",
    "23.07.2000",
    "25.01.2000",
    "01.07.2000",
    "19.07.2000",
    "14.06.2000",
    "20.10.2000",
    "31.05.2000",
    "18.11.2000",
    "27.09.2000",
    "10.10.2000",
    "30.11.2000",
    "13.03.2000",
    "29.06.2000",
)

CSO_NODE_IDS = ["T1", "T2", "T3", "T4", "T5", "T6", "CSO7", "CSO8", "CSO9", "CSO10"]
WORKER_ID_PATTERN = re.compile(r"worker(\d+)")
EVENT_ID_PATTERN = re.compile(r"_event(.+)$")


def _format_swmm_date(value: datetime) -> str:
    return value.strftime("%m/%d/%Y")


def _validate_shared_root_setup() -> None:
    # Multi-node runs require a shared root visible at the same absolute path on all nodes.
    if not SHARED_ROOT.exists():
        raise FileNotFoundError(
            f"Shared root does not exist: {SHARED_ROOT}. "
            f"Set {SHARED_ROOT_ENV_VAR} to a shared filesystem path."
        )
    if not BASE_INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Base SWMM input does not exist under the shared root: {BASE_INPUT_FILE}"
        )


def _event_spec_from_date(event_date: str, partition_index: int, prefix: str) -> EventSpec:
    # Create a temporary event-window spec until scenario event config exists.
    start = datetime.strptime(event_date, "%d.%m.%Y")
    end = start + timedelta(days=EVENT_DURATION_DAYS)
    date_stamp = start.strftime("%Y%m%d")
    return EventSpec(
        event_id=f"{prefix}_{date_stamp}_{partition_index:03d}",
        base_input_file=BASE_INPUT_FILE,
        overrides={
            "options": {
                "START_DATE": _format_swmm_date(start),
                "START_TIME": "00:00:00",
                "REPORT_START_DATE": _format_swmm_date(start),
                "REPORT_START_TIME": "00:00:00",
                "END_DATE": _format_swmm_date(end),
                "END_TIME": "00:00:00",
            }
        },
        metadata={
            "event_date": event_date,
            "window_start": start.isoformat(),
            "window_end": end.isoformat(),
        },
    )


def _build_seeded_split(event_dates: tuple[str, ...], seed: int) -> tuple[list[str], list[str]]:
    # Use a deterministic shuffle so train/eval selection is reproducible.
    items = list(event_dates)
    random.Random(seed).shuffle(items)
    items = items[:MAX_EVENT_COUNT]
    split_index = int(len(items) * TRAIN_FRACTION)
    return items[:split_index], items[split_index:]


def _partition_event_configs(event_dates: list[str], prefix: str) -> dict[int, tuple[dict[str, Any], ...]]:
    # Encode one event per partition so RLlib can route them through event_map.
    configs: dict[int, tuple[dict[str, Any], ...]] = {}
    for partition_index, event_date in enumerate(event_dates):
        event_spec = _event_spec_from_date(event_date, partition_index, prefix)
        configs[partition_index] = (
            {
                "event_id": event_spec.event_id,
                "inp_path": str(event_spec.base_input_file),
                "input_overrides": dict(event_spec.overrides),
            },
        )
    return configs


def _summarize_logged_train_artifacts(run_dir: Path) -> dict[str, object]:
    # Summarize which rollout workers and event ids produced train artifacts.
    train_dir = run_dir / "artifacts" / "train"
    worker_ids: set[int] = set()
    event_ids: set[str] = set()
    file_count = 0
    if not train_dir.exists():
        return {
            "train_artifact_dir": str(train_dir),
            "train_artifact_file_count": file_count,
            "observed_worker_ids": [],
            "observed_event_ids": [],
        }
    for csv_path in train_dir.rglob("*.csv"):
        file_count += 1
        stem = csv_path.stem
        worker_match = WORKER_ID_PATTERN.search(stem)
        if worker_match is not None:
            worker_ids.add(int(worker_match.group(1)))
        event_match = EVENT_ID_PATTERN.search(stem)
        if event_match is not None:
            event_ids.add(event_match.group(1))
    return {
        "train_artifact_dir": str(train_dir),
        "train_artifact_file_count": file_count,
        "observed_worker_ids": sorted(worker_ids),
        "observed_event_ids": sorted(event_ids),
    }


def _build_run_spec() -> PpoTrainingSpec:
    _validate_shared_root_setup()
    train_dates, eval_dates = _build_seeded_split(EVENT_DATES, SPLIT_SEED)
    train_partition_event_configs = _partition_event_configs(train_dates, "train")
    eval_partition_event_configs = _partition_event_configs(eval_dates, "eval")
    num_partitions = max(len(train_partition_event_configs), len(eval_partition_event_configs))

    run_context = TrainingRunContext(
        experiment_id=EXPERIMENT_ID,
        run_id=RUN_ID,
        output_root=OUTPUT_ROOT,
        num_partitions=num_partitions,
        scheduler_job_id=os.environ.get("SLURM_JOB_ID"),
        scheduler_task_id=os.environ.get("SLURM_ARRAY_TASK_ID"),
        tracking_uri=os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_MLFLOW_TRACKING_URI),
        tracking_experiment=EXPERIMENT_ID,
        metadata={
            "shared_root": str(SHARED_ROOT),
            "run_purpose": RUN_PURPOSE,
            "run_variant": RUN_VARIANT,
            "run_timestamp": RUN_TIMESTAMP,
            "split_seed": SPLIT_SEED,
            "max_event_count": MAX_EVENT_COUNT,
            "train_event_dates": train_dates,
            "eval_event_dates": eval_dates,
        },
    )

    training_run = TrainingRunSpec(
        context=run_context,
        topology=DistributedTopology(
            num_remote_workers=NUM_REMOTE_WORKERS,
            create_local_worker=CREATE_LOCAL_WORKER,
            num_learners=1,
            num_gpus=0.0,
        ),
        training_iterations=TRAINING_ITERATIONS,
        train_batch_size_per_learner=TRAIN_BATCH_SIZE_PER_LEARNER,
        framework="torch",
        partition_event_configs=train_partition_event_configs,
        metadata={
            "shared_root": str(SHARED_ROOT),
            "run_purpose": RUN_PURPOSE,
            "run_variant": RUN_VARIANT,
            "run_timestamp": RUN_TIMESTAMP,
            "train_event_dates": train_dates,
            "eval_event_dates": eval_dates,
            "split_seed": SPLIT_SEED,
            "max_event_count": MAX_EVENT_COUNT,
        },
    )

    observation_spec = [
        signal.node("T3").water_level,
        signal.node("T4").water_level,
        signal.system().rainfall,
        signal.system().rainfall_cumulative,
        signal.system().rainfall_past(15),
        signal.system().rainfall_forecast(60),
    ]

    env_config = {
        "inp_path": str(BASE_INPUT_FILE),
        "observation_spec": observation_spec,
        "control_specs": [
            ControlSpec(
                asset_type="orifice",
                target_name="V3",
                control_field="setting",
                action_mode="continuous",
                bounds=(0.0, 1.0),
            ),
            ControlSpec(
                asset_type="orifice",
                target_name="V4",
                control_field="setting",
                action_mode="continuous",
                bounds=(0.0, 1.0),
            ),
        ],
        "reward_fn": make_cso_penalty_with_action(
            cso_node_ids=CSO_NODE_IDS,
            weight=1.0,
            scale=1000.0,
            action_mag_weight=0.0,
            action_delta_weight=0.0,
        ),
        "control_interval_sec": 300,
        "precip_forecast": {"source": "inp_perfect"},
    }

    return PpoTrainingSpec(
        run=training_run,
        env_config=env_config,
        evaluation_interval=EVALUATION_INTERVAL,
        evaluation_duration=max(1, len(eval_partition_event_configs)),
        evaluation_duration_unit="episodes",
        evaluation_num_env_runners=1,
        evaluation_partition_event_configs=eval_partition_event_configs,
        train_episode_artifact_mode="none",
        eval_episode_artifact_mode="full",
        network_hidden_layers=(128, 128),
        minibatch_size=MINIBATCH_SIZE,
        num_epochs=NUM_EPOCHS,
        algo_config_overrides={"lr": 3e-4, "gamma": 0.99},
        extra_tune_config={
            "storage_path": str(OUTPUT_ROOT),
            "exp_name": RUN_ID,
        },
    )


RLIB_SPEC = _build_run_spec()


def main() -> None:
    train_dates = list(RLIB_SPEC.run.metadata["train_event_dates"])
    eval_dates = list(RLIB_SPEC.run.metadata["eval_event_dates"])
    worker_index_offset = 0 if RLIB_SPEC.run.topology.create_local_worker else 1
    print("first_ppo_shared_root", {"shared_root": str(SHARED_ROOT), "base_input_file": str(BASE_INPUT_FILE)})
    print("first_ppo_action_preview", preview_decoded_action(RLIB_SPEC.env_config))
    print(
        "first_ppo_train_worker_event_plan",
        build_worker_event_plan(
            num_partitions=RLIB_SPEC.run.context.num_partitions,
            num_workers=RLIB_SPEC.run.topology.total_rollout_workers,
            partition_event_configs=RLIB_SPEC.run.partition_event_configs,
            worker_index_offset=worker_index_offset,
        ),
    )
    print(
        "first_ppo_eval_dates",
        {
            "split_seed": SPLIT_SEED,
            "train_event_dates": train_dates,
            "eval_event_dates": eval_dates,
        },
    )
    tuner = build_tuner(RLIB_SPEC)
    results = fit_tuner_and_raise(tuner, run_label="First PPO training run")
    first_result = next(iter(results), None)
    if first_result is not None and first_result.path:
        print("first_ppo_train_artifact_summary", _summarize_logged_train_artifacts(Path(first_result.path)))
    print_result(
        "first_ppo_training",
        run_id=RLIB_SPEC.run.context.run_id,
        experiment_id=RLIB_SPEC.run.context.experiment_id,
        train_events=len(train_dates),
        eval_events=len(eval_dates),
        total_rollout_workers=RLIB_SPEC.run.topology.total_rollout_workers,
        trials=len(results),
        output_root=str(RLIB_SPEC.run.context.output_root),
    )


if __name__ == "__main__":
    main()
