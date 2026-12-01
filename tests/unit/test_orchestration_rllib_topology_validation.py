from __future__ import annotations

"""Unit tests for invalid RLlib execution topology combinations.

These tests focus on guardrails around unsupported rollout configurations for
the PySWMM-backed env, such as legacy vectorized-env settings and rollout
topologies that oversubscribe partitioned event ownership.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest

from swmm_pilot.orchestration.backends.rllib.adapter import validate_rllib_execution_spec
from swmm_pilot.training import (
    DistributedTopology,
    TrainingRunContext,
    TrainingRunSpec,
)
from swmm_pilot.training.rllib_algo_ppo import PpoTrainingSpec


def test_validate_rllib_execution_spec_rejects_legacy_vectorized_env_topology() -> None:
    # Legacy vectorized RLlib topologies must be rejected for the PySWMM-backed env.
    spec = PpoTrainingSpec(
        run=TrainingRunSpec(
            context=TrainingRunContext(
                experiment_id="exp_train",
                run_id="run_train",
                output_root=Path("runs/test_training"),
            ),
            topology=SimpleNamespace(
                num_remote_workers=2,
                create_local_worker=False,
                num_envs_per_worker=2,
                total_rollout_workers=2,
            ),
        ),
        env_config={},
    )

    with pytest.raises(ValueError, match="not supported"):
        validate_rllib_execution_spec(spec)


def test_validate_rllib_execution_spec_rejects_more_workers_than_partitions() -> None:
    # Partitioned-event runs must not oversubscribe workers beyond the available partitions.
    spec = PpoTrainingSpec(
        run=TrainingRunSpec(
            context=TrainingRunContext(
                experiment_id="exp_train",
                run_id="run_train",
                output_root=Path("runs/test_training"),
                num_partitions=2,
            ),
            topology=DistributedTopology(
                num_remote_workers=2,
                create_local_worker=True,
            ),
            partition_event_configs={
                0: ({"event_id": "event_0", "inp_path": "event_0.inp"},),
                1: ({"event_id": "event_1", "inp_path": "event_1.inp"},),
            },
        ),
        env_config={},
    )

    with pytest.raises(ValueError, match="more rollout workers than partitions"):
        validate_rllib_execution_spec(spec)


def test_validate_rllib_execution_spec_rejects_local_train_with_local_eval() -> None:
    # PySWMM cannot host both local training and local evaluation in one Python process.
    spec = PpoTrainingSpec(
        run=TrainingRunSpec(
            context=TrainingRunContext(
                experiment_id="exp_train",
                run_id="run_train",
                output_root=Path("runs/test_training"),
            ),
            topology=DistributedTopology(
                num_remote_workers=0,
                create_local_worker=True,
            ),
        ),
        env_config={},
        evaluation_interval=1,
        evaluation_num_env_runners=0,
    )

    with pytest.raises(ValueError, match="evaluation_num_env_runners > 0 or disable evaluation"):
        validate_rllib_execution_spec(spec)

