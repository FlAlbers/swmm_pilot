"""Short RLlib Tune training smoke test for SwmmGym.

This script stays Python-first on purpose:
- no CLI surface
- explicit observation and control-target config
- explicit run/output conventions

It also previews how the configured control targets parse one sampled raw
action through the current SwmmGym action-decoding path before training starts.
"""

from __future__ import annotations

import os
import warnings
from typing import Any

from ray.util.annotations import RayDeprecationWarning

from scripts.smoke_tests._shared import print_result, resolve_smoke_astlingen_input
from swmm_pilot.env.swmm_gym import ControlSpec
from swmm_pilot.training import (
    DistributedTopology,
    TrainingRunContext,
    TrainingRunSpec,
    build_worker_event_plan,
)
from swmm_pilot.training.rllib_algo_ppo import (
    PpoTrainingSpec,
    preview_decoded_action,
)
from swmm_pilot.training.rllib_runtime import build_tuner
from swmm_pilot.legacy_rewards import make_cso_penalty_with_action

warnings.filterwarnings("ignore", category=RayDeprecationWarning)

ASTLINGEN_INPUT_PATH = str(resolve_smoke_astlingen_input())

RUN_CONTEXT = TrainingRunContext(
    experiment_id="swmm_rllib_train_tune",
    run_id="swmm_rllib_train_tune",
    output_root=os.path.abspath("runs/ray_results"),
    num_partitions=2,
    scheduler_job_id=os.environ.get("SLURM_JOB_ID"),
    scheduler_task_id=os.environ.get("SLURM_ARRAY_TASK_ID"),
)

TRAIN_RUN = TrainingRunSpec(
    context=RUN_CONTEXT,
    topology=DistributedTopology(
        num_remote_workers=1,
        create_local_worker=True,
        num_learners=1,
        num_gpus=0.0,
    ),
    training_iterations=2,
    train_batch_size_per_learner=512,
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
    *(f"node.{node_id}.depth" for node_id in ["T1", "T2", "T3", "T4", "T5", "T6"]),
    *(f"node.{node_id}.flood_vol_delta" for node_id in ["T1", "T2", "T3", "T4", "T5", "T6"]),
    *(f"link.{link_id}.flow" for link_id in ["V1", "V2", "V3", "V4"]),
    "system.rainfall",
    "system.flood_vol_delta",
    "system.time_sin",
    "system.time_cos",
]

ACTION_TARGET_SPECS: list[dict[str, Any]] = [
    {
        "asset_type": "orifice",
        "target_name": "V1",
        "control_field": "setting",
        "action_mode": "discrete",
        "discrete_values": (0.0, 0.5, 1.0),
    },
    {
        "asset_type": "orifice",
        "target_name": "V2",
        "control_field": "setting",
        "action_mode": "discrete",
        "discrete_values": (0.0, 0.5, 1.0),
    },
    {
        "asset_type": "orifice",
        "target_name": "V3",
        "control_field": "setting",
        "action_mode": "discrete",
        "discrete_values": (0.0, 0.5, 1.0),
    },
    {
        "asset_type": "orifice",
        "target_name": "V4",
        "control_field": "setting",
        "action_mode": "discrete",
        "discrete_values": (0.0, 0.5, 1.0),
    },
]

CSO_NODE_IDS = ["T1", "T2", "T3", "T4", "T5", "T6", "CSO7", "CSO8", "CSO9", "CSO10"]


def _parse_control_specs(specs: list[dict[str, Any]]) -> list[ControlSpec]:
    """Resolve dict-style smoke-script target config into ControlSpec objects."""
    return [
        ControlSpec(
            asset_type=str(spec["asset_type"]),
            target_name=str(spec["target_name"]),
            control_field=str(spec["control_field"]),
            action_mode=str(spec.get("action_mode", "continuous")),
            bounds=spec.get("bounds"),
            discrete_values=tuple(spec["discrete_values"]) if spec.get("discrete_values") is not None else None,
            label=spec.get("label"),
        )
        for spec in specs
    ]


CONTROL_SPECS = _parse_control_specs(ACTION_TARGET_SPECS)

ENV_CONFIG: dict[str, Any] = {
    "inp_path": ASTLINGEN_INPUT_PATH,
    "observation_spec": OBSERVATION_SPEC,
    "control_specs": CONTROL_SPECS,
    "reward_fn": make_cso_penalty_with_action(
        cso_node_ids=CSO_NODE_IDS,
        weight=1.0,
        scale=1000.0,
        action_mag_weight=0.001,
        action_delta_weight=0.001,
    ),
    "control_interval_sec": 300,
    "max_steps": 32,
}

RLIB_SPEC = PpoTrainingSpec(
    run=TRAIN_RUN,
    env_config=ENV_CONFIG,
    minibatch_size=64,
    extra_tune_config={"storage_path": str(TRAIN_RUN.context.output_root), "exp_name": TRAIN_RUN.context.run_id},
)


def main() -> None:
    print("rllib_train_tune_action_preview", preview_decoded_action(ENV_CONFIG))
    print(
        "rllib_train_tune_worker_event_plan",
        build_worker_event_plan(
            num_partitions=RLIB_SPEC.run.context.num_partitions,
            num_workers=RLIB_SPEC.run.topology.total_rollout_workers,
            partition_event_configs=RLIB_SPEC.run.partition_event_configs,
        ),
    )
    tuner = build_tuner(RLIB_SPEC)
    results = tuner.fit()
    print_result(
        "smoke_test_rllib_train_tune",
        trials=len(results),
        run_id=TRAIN_RUN.context.run_id,
        total_rollout_workers=TRAIN_RUN.topology.total_rollout_workers,
        num_partitions=TRAIN_RUN.context.num_partitions,
    )


if __name__ == "__main__":
    main()
