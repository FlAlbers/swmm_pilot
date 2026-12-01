"""Unit tests for the framework-facing Tune study helpers."""

from __future__ import annotations

from pathlib import Path

import pytest

from swmm_pilot import signal
from swmm_pilot.orchestration import EventSpec
from swmm_pilot.scenario_tools.scenario import Scenario
from swmm_pilot.training.rllib_runtime import _ensure_tune_objective_metric
from swmm_pilot.training import (
    PpoConfig,
    RunConfig,
    SamplingConfig,
    TrainingSpec,
    TuneSpec,
    materialize_tune_trial_training_spec,
    validate_tune_search_space_paths,
)


def _base_training_spec() -> TrainingSpec:
    return TrainingSpec(
        scenario=Scenario(
            inp_path="tests/data/astlingen/Astlingen_SWMM.inp",
            observation_spec=[signal.node("T1").depth],
            train_events=[
                EventSpec(
                    event_id="train_0",
                    base_input_file=Path("train_0.inp"),
                    overrides={
                        "options": {
                            "START_DATE": "10/04/2000",
                            "START_TIME": "00:00:00",
                            "END_DATE": "10/04/2000",
                            "END_TIME": "06:00:00",
                        }
                    },
                ),
            ],
            control_interval_sec=300,
        ),
        run=RunConfig(
            experiment_id="exp_tune_spec",
            run_id="run_tune_spec",
            output_root="runs/test_training",
        ),
        algorithm=PpoConfig(
            learning_rate=1e-3,
            gamma=0.995,
            network_hidden_layers=(128, 128),
        ),
        sampling=SamplingConfig(
            preserve_episodes=True,
            fragment_length=64,
        ),
        training_iterations=40,
        max_env_steps=100_000,
    )


def test_materialize_tune_trial_training_spec_applies_framework_overrides() -> None:
    tune_spec = TuneSpec(
        base=_base_training_spec(),
        metric="val/metric/cso_volume",
        mode="min",
        search_space={
            "algorithm.learning_rate": [1e-4, 3e-4],
            "sampling.fragment_length": [32, 64],
        },
    )

    trial_spec = materialize_tune_trial_training_spec(
        tune_spec,
        {
            "algorithm.learning_rate": 3e-4,
            "sampling.fragment_length": 32,
        },
        trial_id="trial_001",
    )

    assert trial_spec.algorithm.learning_rate == pytest.approx(3e-4)
    assert trial_spec.sampling.fragment_length == 32
    assert trial_spec.run.run_id == "run_tune_spec_trial_001"
    assert trial_spec.metadata["tune_trial_id"] == "trial_001"
    assert trial_spec.metadata["tune_overrides"] == {
        "algorithm.learning_rate": 3e-4,
        "sampling.fragment_length": 32,
    }


def test_validate_tune_search_space_paths_rejects_resource_affecting_fields() -> None:
    tune_spec = TuneSpec(
        base=_base_training_spec(),
        metric="val/metric/cso_volume",
        mode="min",
        search_space={
            "topology.num_remote_workers": [4, 8],
        },
    )

    with pytest.raises(ValueError, match="resource-stable field paths"):
        validate_tune_search_space_paths(tune_spec)


def test_ensure_tune_objective_metric_uses_train_fallback_then_carries_forward() -> None:
    first_metrics, first_value = _ensure_tune_objective_metric(
        {"train/metric/cso_volume": 123.0},
        objective_metric_key="val/metric/cso_volume",
        previous_value=None,
    )
    assert first_metrics["val/metric/cso_volume"] == pytest.approx(123.0)
    assert first_value == pytest.approx(123.0)

    second_metrics, second_value = _ensure_tune_objective_metric(
        {"training_iteration": 2},
        objective_metric_key="val/metric/cso_volume",
        previous_value=first_value,
    )
    assert second_metrics["val/metric/cso_volume"] == pytest.approx(123.0)
    assert second_value == pytest.approx(123.0)
