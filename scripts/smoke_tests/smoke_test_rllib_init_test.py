"""Minimal RLlib initialization smoke test for SwmmGym."""

from __future__ import annotations

import os
from typing import Any

import ray

from scripts.smoke_tests._shared import (
    build_standalone_algo_with_storage,
    resolve_smoke_astlingen_input,
)
from swmm_pilot.env.swmm_gym import ControlSpec
from swmm_pilot.training import DistributedTopology, TrainingRunContext, TrainingRunSpec
from swmm_pilot.training.rllib_algo_ppo import (
    PpoTrainingSpec,
    build_rllib_ppo_config,
    preview_decoded_action,
)
from swmm_pilot.training.rllib_runtime import build_training_run_result

OBSERVATION_SPEC = [
    "node.J1.depth",
    "node.J1.flood_vol_delta",
    "link.C1.flow",
    "system.rainfall",
    "system.flood_vol_delta",
    "system.time_sin",
    "system.time_cos",
]

CONTROL_SPECS = [
    ControlSpec(
        asset_type="orifice",
        target_name="V1",
        control_field="setting",
        action_mode="continuous",
        bounds=(0.0, 1.0),
    )
]

ENV_CONFIG: dict[str, Any] = {
    "inp_path": str(resolve_smoke_astlingen_input()),
    "observation_spec": OBSERVATION_SPEC,
    "control_specs": CONTROL_SPECS,
    "control_interval_sec": 60,
    "max_steps": 16,
}

RUN_CONTEXT = TrainingRunContext(
    experiment_id="swmm_rllib_init_test",
    run_id="swmm_rllib_init_test",
    output_root=os.path.abspath("runs/ray_results"),
    scheduler_job_id=os.environ.get("SLURM_JOB_ID"),
    scheduler_task_id=os.environ.get("SLURM_ARRAY_TASK_ID"),
)

TRAIN_RUN = TrainingRunSpec(
    context=RUN_CONTEXT,
    topology=DistributedTopology(
        num_remote_workers=0,
        create_local_worker=True,
        num_learners=1,
        num_gpus=0.0,
    ),
    training_iterations=1,
    train_batch_size_per_learner=256,
    framework="torch",
)

RLIB_SPEC = PpoTrainingSpec(
    run=TRAIN_RUN,
    env_config=ENV_CONFIG,
    evaluation_interval=0,
)


def main() -> None:
    trial_dir = RUN_CONTEXT.output_root / RUN_CONTEXT.run_id
    trial_dir.mkdir(parents=True, exist_ok=True)
    print("rllib_init_test_action_preview", preview_decoded_action(ENV_CONFIG))
    ray.init(
        ignore_reinit_error=True,
        include_dashboard=False,
    )
    algo_config = build_rllib_ppo_config(RLIB_SPEC, str(trial_dir))
    algo = build_standalone_algo_with_storage(
        algo_config,
        output_root=RUN_CONTEXT.output_root,
        experiment_id=RUN_CONTEXT.experiment_id,
        run_id=RUN_CONTEXT.run_id,
    )
    try:
        algo.train()
    finally:
        algo.stop()
        ray.shutdown()

    result = build_training_run_result(RLIB_SPEC)
    print(
        "rllib_init_test_execution_summary",
        {
            "run_id": result.run_id,
            "backend": result.backend_name,
            "total_rollout_workers": result.total_rollout_workers,
            "partition_count": result.partition_count,
        },
    )


if __name__ == "__main__":
    main()
