"""Local end-to-end smoke test for distributed-style RLlib training.

This script runs on a single machine but exercises the distributed training
shape:
- one learner process
- two rollout workers
- worker-specific event partition routing into SwmmGym

It is intended to validate the RLlib execution backend locally before
trying a real multi-node Slurm/Ray deployment.

Important: this smoke test must use real Ray worker processes. PySWMM/SWMM
cannot run multiple simulations inside a single Python process, so Ray
``local_mode=True`` is incompatible with multi-worker SWMM execution.
"""

from __future__ import annotations

import os
import shutil
import warnings
from pathlib import Path
from typing import Iterable

import ray
from ray.util.annotations import RayDeprecationWarning

from scripts.smoke_tests._shared import (
    build_standalone_algo_with_storage,
    print_result,
    resolve_smoke_astlingen_input,
)
from swmm_pilot.env.swmm_gym import ControlSpec
from swmm_pilot.training import (
    DistributedTopology,
    TrainingRunContext,
    TrainingRunSpec,
    build_worker_event_plan,
)
from swmm_pilot.training.rllib_algo_ppo import (
    PpoTrainingSpec,
    build_rllib_ppo_config,
    preview_decoded_action,
)
from swmm_pilot.training.rllib_runtime import build_training_run_result

warnings.filterwarnings("ignore", category=RayDeprecationWarning)

ASTLINGEN_INPUT_PATH = str(resolve_smoke_astlingen_input())

RUN_CONTEXT = TrainingRunContext(
    experiment_id="swmm_rllib_distributed_local",
    run_id="swmm_rllib_distributed_local",
    output_root=Path("runs/ray_results").resolve(),
    num_partitions=2,
)

TRAIN_RUN = TrainingRunSpec(
    context=RUN_CONTEXT,
    topology=DistributedTopology(
        num_remote_workers=2,
        create_local_worker=False,
        num_learners=1,
        num_gpus=0.0,
    ),
    training_iterations=1,
    train_batch_size_per_learner=8,
    framework="torch",
    partition_event_configs={
        0: (
            {
                "event_id": "astlingen_partition_0",
                "inp_path": ASTLINGEN_INPUT_PATH,
            },
        ),
        1: (
            {
                "event_id": "astlingen_partition_1",
                "inp_path": ASTLINGEN_INPUT_PATH,
            },
        ),
    },
)

OBSERVATION_SPEC = [
    "node.J1.depth",
    "node.J1.flood_vol_delta",
    "link.C1.flow",
    "system.rainfall",
    "system.flood_vol_delta",
    "system.time_sin",
    "system.time_cos",
]

ENV_CONFIG = {
    "inp_path": ASTLINGEN_INPUT_PATH,
    "observation_spec": OBSERVATION_SPEC,
    "control_specs": [
        ControlSpec(
            asset_type="orifice",
            target_name="V1",
            control_field="setting",
            action_mode="continuous",
            bounds=(0.0, 1.0),
        )
    ],
    "control_interval_sec": 300,
    "max_steps": 4,
}

RLIB_SPEC = PpoTrainingSpec(
    run=TRAIN_RUN,
    env_config=ENV_CONFIG,
    evaluation_interval=0,
    minibatch_size=8,
    env_runner_overrides={
        "sample_timeout_s": 60.0,
        "rollout_fragment_length": 4,
    },
)


def _collect_logged_event_ids(train_artifact_dir: Path) -> set[str]:
    """Return event ids observed in env-native train CSV artifact names."""
    event_ids: set[str] = set()
    if not train_artifact_dir.exists():
        return event_ids
    for csv_path in train_artifact_dir.rglob("*.csv"):
        stem = csv_path.stem
        marker = "_event"
        if marker not in stem:
            continue
        event_ids.add(stem.split(marker, 1)[1])
    return event_ids


def _expected_event_ids(worker_event_plan: dict[int, dict[str, object]]) -> set[str]:
    """Return the set of event ids expected from the worker event plan."""
    event_ids: set[str] = set()
    for worker_payload in worker_event_plan.values():
        owned_event_ids = worker_payload.get("owned_event_ids", [])
        if isinstance(owned_event_ids, Iterable) and not isinstance(owned_event_ids, (str, bytes)):
            event_ids.update(str(event_id) for event_id in owned_event_ids)
    return event_ids


def main() -> None:
    trial_dir = RUN_CONTEXT.output_root / RUN_CONTEXT.run_id
    if trial_dir.exists():
        shutil.rmtree(trial_dir)
    trial_dir.mkdir(parents=True, exist_ok=True)

    worker_event_plan = build_worker_event_plan(
        num_partitions=TRAIN_RUN.context.num_partitions,
        num_workers=TRAIN_RUN.topology.total_rollout_workers,
        partition_event_configs=TRAIN_RUN.partition_event_configs,
        worker_index_offset=1,
    )
    print("rllib_distributed_local_action_preview", preview_decoded_action(ENV_CONFIG))
    print("rllib_distributed_local_worker_event_plan", worker_event_plan)

    ray.init(
        ignore_reinit_error=True,
        include_dashboard=False,
        num_cpus=4,
        local_mode=False,
    )
    algo_config = build_rllib_ppo_config(RLIB_SPEC, str(trial_dir))
    algo = build_standalone_algo_with_storage(
        algo_config,
        output_root=RUN_CONTEXT.output_root,
        experiment_id=RUN_CONTEXT.experiment_id,
        run_id=RUN_CONTEXT.run_id,
    )
    try:
        result = algo.train()
    finally:
        algo.stop()
        ray.shutdown()

    training_result = build_training_run_result(RLIB_SPEC)
    observed_event_ids = _collect_logged_event_ids(trial_dir / "artifacts" / "train")
    expected_event_ids = _expected_event_ids(worker_event_plan)
    missing_event_ids = sorted(expected_event_ids - observed_event_ids)
    if missing_event_ids:
        raise RuntimeError(
            "Distributed local smoke run did not log train artifacts for all partitions. "
            f"missing_event_ids={missing_event_ids} observed_event_ids={sorted(observed_event_ids)}"
        )
    print_result(
        "smoke_test_rllib_distributed_local",
        run_id=training_result.run_id,
        total_rollout_workers=training_result.total_rollout_workers,
        partition_count=training_result.partition_count,
        episodes_total=result.get("env_runners/num_episodes"),
        train_iter=result.get("training_iteration"),
        logged_event_ids=sorted(observed_event_ids),
        output_dir=training_result.output_dir,
    )


if __name__ == "__main__":
    main()
