from __future__ import annotations

from inspect import Parameter, signature
from pathlib import Path

import pytest

from swmm_pilot import signal
from swmm_pilot.env.control_contract import ControlSpec
from swmm_pilot.orchestration import EventSpec
from swmm_pilot.scenario_tools import (
    Scenario,
    ScenarioEvent,
    build_buffered_event_specs,
    build_event_specs_from_events,
    build_partition_event_configs,
    prepare_scenario_training_inputs,
)
from dataclasses import dataclass, field

from swmm_pilot.training import AlgorithmSpec, DistributedTopology
from swmm_pilot.training import (
    EvaluationConfig,
    PpoConfig,
    RllibAlgorithmConfig,
    RllibBackendConfig,
    RunConfig,
    SacConfig,
    SamplingConfig,
    TrainingSpec,
)
from swmm_pilot.training.runtime import compile_training_spec
from swmm_pilot.training.rllib_algo_generic import (
    RllibTrainingSpec,
    build_rllib_generic_config,
)
from swmm_pilot.training.rllib_batching import (
    DEFAULT_AUTO_TRAIN_BATCH_SIZE_PER_LEARNER,
    DEFAULT_SWMM_ROLLOUT_FRAGMENT_LENGTH,
)
from swmm_pilot.training.rllib_algo_sac import SacTrainingSpec
from swmm_pilot.training.rllib_algo_ppo import PpoTrainingSpec
from swmm_pilot.training.rllib_runtime import _build_shared_tune_param_space
from swmm_pilot.training.rllib_runtime_adapter import get_rllib_runtime_adapter


def test_training_seed_does_not_shift_positional_budget_arguments() -> None:
    parameters = signature(TrainingSpec).parameters
    assert parameters["seed"].kind == Parameter.KEYWORD_ONLY
    positional_names = [
        name for name, parameter in parameters.items()
        if parameter.kind == Parameter.POSITIONAL_OR_KEYWORD
    ]
    assert positional_names[-4:] == [
        "training_iterations", "max_env_steps", "max_wall_time_s", "metadata",
    ]


@pytest.mark.parametrize("algorithm", [PpoConfig(), SacConfig(), RllibAlgorithmConfig(algorithm_name="DQN")])
@pytest.mark.parametrize(
    "requested, overrides, effective",
    [(777, {}, 777), (777, {"seed": 0}, 0), (None, {"seed": 42}, 42), (777, {"seed": None}, None)],
)
def test_rllib_records_effective_training_seed(algorithm, requested, overrides, effective) -> None:
    spec = compile_training_spec(TrainingSpec(
        scenario=Scenario(
            inp_path="model.inp",
            observation_spec=[signal.node("T1").depth],
            train_events=[EventSpec(event_id="train", base_input_file=Path("model.inp"))],
        ),
        run=RunConfig(experiment_id="seed_test", run_id="seed_test", output_root="runs/test_training"),
        algorithm=algorithm,
        seed=requested,
        rllib=RllibBackendConfig(algo_config=overrides),
    ))

    assert spec.algo_config_overrides["seed"] == effective
    assert spec.run.context.metadata["seed"] == effective
    manifest = get_rllib_runtime_adapter(spec).build_manifest_fields(spec)
    assert manifest["training"]["seed"] == effective
    params = _build_shared_tune_param_space(spec, initial_checkpoint_path=None, initial_checkpoint_iteration=None)
    assert params["seed"] == effective


def test_build_partition_event_configs_accepts_explicit_event_list() -> None:
    events = [
        EventSpec(event_id="train_a", base_input_file=Path("a.inp")),
        EventSpec(event_id="train_b", base_input_file=Path("b.inp")),
        EventSpec(
            event_id="train_c",
            base_input_file=Path("c.inp"),
            overrides={"options": {"START_DATE": "10/04/2000"}},
        ),
    ]

    partition_event_configs = build_partition_event_configs(events, num_partitions=2)

    assert [item["event_id"] for item in partition_event_configs[0]] == ["train_a", "train_c"]
    assert [item["event_id"] for item in partition_event_configs[1]] == ["train_b"]
    assert partition_event_configs[0][1]["input_overrides"] == {
        "options": {"START_DATE": "10/04/2000"}
    }


def test_build_buffered_event_specs_applies_lead_and_tail_buffers() -> None:
    events = build_buffered_event_specs(
        [("2000-10-04T08:00:00", "2000-10-04T10:00:00")],
        prefix="train",
        base_input_file=Path("model.inp"),
        lead_hours=6.0,
        tail_hours=12.0,
    )

    assert len(events) == 1
    assert events[0].overrides["options"] == {
        "START_DATE": "10/04/2000",
        "START_TIME": "02:00:00",
        "END_DATE": "10/04/2000",
        "END_TIME": "22:00:00",
    }


def test_build_event_specs_from_events_supports_ids_and_per_event_buffers() -> None:
    events = build_event_specs_from_events(
        [
            ScenarioEvent(
                event_id="storm_a",
                start="2000-10-04T08:00:00",
                end="2000-10-04T10:00:00",
            ),
            ScenarioEvent(
                event_id="storm_b",
                start="2000-10-05T08:00:00",
                end="2000-10-05T10:00:00",
                lead_hours=1.0,
                tail_hours=3.0,
            ),
        ],
        prefix="train",
        base_input_file=Path("model.inp"),
        lead_hours=6.0,
        tail_hours=12.0,
    )

    assert [event.event_id for event in events] == ["storm_a", "storm_b"]
    assert events[0].overrides["options"] == {
        "START_DATE": "10/04/2000",
        "START_TIME": "02:00:00",
        "END_DATE": "10/04/2000",
        "END_TIME": "22:00:00",
    }
    assert events[1].overrides["options"] == {
        "START_DATE": "10/05/2000",
        "START_TIME": "07:00:00",
        "END_DATE": "10/05/2000",
        "END_TIME": "13:00:00",
    }
def test_prepare_scenario_training_inputs_builds_runtime_payloads() -> None:
    scenario = Scenario(
        inp_path="tests/data/astlingen/Astlingen_SWMM.inp",
        observation_spec=[
            signal.node("T1").depth,
            signal.link("V2").current_setting,
        ],
        control_specs=[
            ControlSpec(
                asset_type="orifice",
                target_name="V2",
                control_field="setting",
                action_mode="discrete",
                discrete_values=(0.0, 0.5, 1.0),
            )
        ],
        reward_fn="reward-placeholder",
        train_events=[
            EventSpec(event_id="train_0", base_input_file=Path("train_0.inp")),
            EventSpec(event_id="train_1", base_input_file=Path("train_1.inp")),
        ],
        eval_events=[
            EventSpec(event_id="eval_0", base_input_file=Path("eval_0.inp")),
        ],
        control_interval_sec=300,
        step_info_signals=[signal.system().routing_stats("flooding")],
        episode_summary_signals=[signal.system().routing_stats("flooding")],
        metadata={"reference": "unit-test"},
    )

    prepared = prepare_scenario_training_inputs(scenario)

    assert prepared.env_config["inp_path"].endswith("Astlingen_SWMM.inp")
    assert prepared.env_config["control_interval_sec"] == 300
    assert prepared.env_config["observation_spec"] == list(scenario.observation_spec)
    assert prepared.env_config["control_specs"] == list(scenario.control_specs)
    assert prepared.env_config["step_info_signal_refs"] == list(scenario.step_info_signals)
    assert prepared.env_config["episode_summary_signal_refs"] == list(
        scenario.episode_summary_signals
    )
    assert prepared.partition_event_configs[0][0]["event_id"] == "train_0"
    assert prepared.partition_event_configs[1][0]["event_id"] == "train_1"
    assert prepared.evaluation_partition_event_configs[0][0]["event_id"] == "eval_0"
    assert prepared.num_partitions == 2
    assert prepared.num_evaluation_events == 1
    assert prepared.metadata["reference"] == "unit-test"
    assert prepared.metadata["train_event_ids"] == ("train_0", "train_1")
    assert prepared.metadata["eval_event_ids"] == ("eval_0",)


def test_prepare_scenario_training_inputs_tracks_observation_normalization() -> None:
    scenario = Scenario(
        inp_path="tests/data/astlingen/Astlingen_SWMM.inp",
        observation_spec=[
            signal.node("T1").depth.normalized(
                scale=5.0,
                clip=(0.0, 2.0),
                label="T1_depth_fraction",
            ),
            signal.link("V2").current_setting,
        ],
    )

    prepared = prepare_scenario_training_inputs(scenario)

    normalization = prepared.metadata["observation_normalization"]
    assert normalization["transform"] == "affine"
    assert normalization["feature_count"] == 1
    assert normalization["features"][0]["source"] == "node.T1.depth"
    assert normalization["features"][0]["scale"] == 5.0
    assert normalization["features"][0]["clip"] == [0.0, 2.0]
    rows = prepared.metadata["observation_spec_rows"]
    assert rows[0]["feature_label"] == "T1_depth_fraction"
    assert rows[0]["transform"] == "affine"
    assert rows[1]["source"] == "link.V2.current_setting"


def test_ppo_training_spec_from_training_spec_builds_run_and_eval_configs() -> None:
    scenario = Scenario(
        inp_path="tests/data/astlingen/Astlingen_SWMM.inp",
        observation_spec=[signal.node("T1").depth],
        control_specs=[
            ControlSpec(
                asset_type="orifice",
                target_name="V2",
                control_field="setting",
                action_mode="discrete",
                discrete_values=(0.0, 1.0),
            )
        ],
        train_events=[
            EventSpec(
                event_id="train_0",
                base_input_file=Path("train_0.inp"),
                overrides={
                    "options": {
                        "START_DATE": "10/04/2000",
                        "START_TIME": "00:00:00",
                        "END_DATE": "10/04/2000",
                        "END_TIME": "01:00:00",
                    }
                },
            ),
        ],
        eval_events=[
            EventSpec(
                event_id="eval_0",
                base_input_file=Path("eval_0.inp"),
                overrides={
                    "options": {
                        "START_DATE": "10/05/2000",
                        "START_TIME": "00:00:00",
                        "END_DATE": "10/05/2000",
                        "END_TIME": "01:00:00",
                    }
                },
            ),
        ],
        control_interval_sec=300,
    )

    training_spec = TrainingSpec(
        scenario=scenario,
        run=RunConfig(
            experiment_id="exp_scenario_api",
            run_id="run_scenario_api",
            output_root="runs/test_training",
        ),
        algorithm=PpoConfig(train_batch_size_per_learner=128),
        topology=DistributedTopology(num_remote_workers=1, create_local_worker=False),
        training_iterations=5,
        evaluation=EvaluationConfig(interval=2),
    )
    spec = PpoTrainingSpec.from_training_spec(training_spec)

    assert spec.run.context.experiment_id == "exp_scenario_api"
    assert spec.run.context.run_id == "run_scenario_api"
    assert spec.run.context.num_partitions == 1
    assert spec.env_config["control_interval_sec"] == 300
    assert spec.run.partition_event_configs[0][0]["event_id"] == "train_0"
    assert spec.evaluation_partition_event_configs[0][0]["event_id"] == "eval_0"
    assert spec.evaluation_interval == 2


def test_rllib_param_space_exposes_observation_normalization_params() -> None:
    scenario = Scenario(
        inp_path="tests/data/astlingen/Astlingen_SWMM.inp",
        observation_spec=[
            signal.node("T1").depth.normalized(
                scale=5.0,
                label="T1_depth_fraction",
            )
        ],
        train_events=[
            EventSpec(event_id="train_0", base_input_file=Path("train_0.inp")),
        ],
    )
    training_spec = TrainingSpec(
        scenario=scenario,
        run=RunConfig(
            experiment_id="exp_normalized_obs",
            run_id="run_normalized_obs",
            output_root="runs/test_training",
        ),
        algorithm=PpoConfig(train_batch_size_per_learner=128),
        topology=DistributedTopology(num_remote_workers=1, create_local_worker=False),
        seed=321,
    )
    spec = PpoTrainingSpec.from_training_spec(training_spec)

    params = _build_shared_tune_param_space(
        spec,
        initial_checkpoint_path=None,
        initial_checkpoint_iteration=None,
    )

    assert params["observation_normalization_enabled"] is True
    assert params["observation_normalization/feature_count"] == 1
    assert params["observation_normalization/transform"] == "affine"
    assert "T1_depth_fraction" in params["observation_normalization/features"]
    assert params["seed"] == 321
    assert "env_config" not in params
    assert params["env_config/observation_count"] == 1
    assert params["env_config/control_interval_sec"] == 60


def test_ppo_training_spec_from_training_spec_derives_batch_size_and_eval_defaults() -> None:
    scenario = Scenario(
        inp_path="tests/data/astlingen/Astlingen_SWMM.inp",
        observation_spec=[signal.node("T1").depth],
        control_specs=[
            ControlSpec(
                asset_type="orifice",
                target_name="V2",
                control_field="setting",
                action_mode="discrete",
                discrete_values=(0.0, 1.0),
            )
        ],
        train_events=[
            EventSpec(event_id="train_0", base_input_file=Path("train_0.inp")),
        ],
        eval_events=[
            EventSpec(
                event_id="eval_0",
                base_input_file=Path("eval_0.inp"),
                overrides={
                    "options": {
                        "START_DATE": "10/04/2000",
                        "START_TIME": "00:00:00",
                        "END_DATE": "10/04/2000",
                        "END_TIME": "00:35:00",
                    }
                },
            ),
        ],
        control_interval_sec=300,
    )

    training_spec = TrainingSpec(
        scenario=scenario,
        run=RunConfig(
            experiment_id="exp_training_spec",
            run_id="run_training_spec",
            output_root="runs/test_training",
        ),
        algorithm=PpoConfig(),
        topology=DistributedTopology(num_remote_workers=2, create_local_worker=False),
        evaluation=EvaluationConfig(interval=3),
        training_iterations=5,
        seed=123,
    )

    spec = PpoTrainingSpec.from_training_spec(training_spec)

    assert spec.run.context.metadata["seed"] == 123
    assert spec.algo_config_overrides["seed"] == 123
    assert spec.run.train_batch_size_per_learner == DEFAULT_AUTO_TRAIN_BATCH_SIZE_PER_LEARNER
    assert spec.env_runner_overrides["rollout_fragment_length"] == DEFAULT_SWMM_ROLLOUT_FRAGMENT_LENGTH
    assert spec.evaluation_interval == 3
    assert spec.evaluation_duration == 1
    assert spec.evaluation_num_env_runners == 1


def test_ppo_training_spec_caps_complete_episode_workers_to_batch_budget() -> None:
    train_events = [
        EventSpec(
            event_id=f"train_long_{index:02d}",
            base_input_file=Path(f"train_long_{index:02d}.inp"),
            overrides={
                "options": {
                    "START_DATE": "10/04/2000",
                    "START_TIME": "00:00:00",
                    "END_DATE": "10/07/2000",
                    "END_TIME": "17:15:00",
                }
            },
        )
        for index in range(24)
    ]
    scenario = Scenario(
        inp_path="tests/data/astlingen/Astlingen_SWMM.inp",
        observation_spec=[signal.node("T1").depth],
        train_events=train_events,
        control_interval_sec=300,
    )

    training_spec = TrainingSpec(
        scenario=scenario,
        run=RunConfig(
            experiment_id="exp_training_spec_cap",
            run_id="run_training_spec_cap",
            output_root="runs/test_training",
        ),
        algorithm=PpoConfig(),
        topology=DistributedTopology(num_remote_workers=24, create_local_worker=False),
    )

    spec = PpoTrainingSpec.from_training_spec(training_spec)

    assert spec.run.train_batch_size_per_learner == DEFAULT_AUTO_TRAIN_BATCH_SIZE_PER_LEARNER
    assert spec.run.topology.num_remote_workers == 15


def test_ppo_training_spec_can_disable_complete_episode_worker_cap() -> None:
    train_events = [
        EventSpec(
            event_id=f"train_long_{index:02d}",
            base_input_file=Path(f"train_long_{index:02d}.inp"),
            overrides={
                "options": {
                    "START_DATE": "10/04/2000",
                    "START_TIME": "00:00:00",
                    "END_DATE": "10/07/2000",
                    "END_TIME": "17:15:00",
                }
            },
        )
        for index in range(24)
    ]
    scenario = Scenario(
        inp_path="tests/data/astlingen/Astlingen_SWMM.inp",
        observation_spec=[signal.node("T1").depth],
        train_events=train_events,
        control_interval_sec=300,
    )

    training_spec = TrainingSpec(
        scenario=scenario,
        run=RunConfig(
            experiment_id="exp_training_spec_no_cap",
            run_id="run_training_spec_no_cap",
            output_root="runs/test_training",
        ),
        algorithm=PpoConfig(),
        topology=DistributedTopology(num_remote_workers=24, create_local_worker=False),
        rllib=RllibBackendConfig(cap_complete_episode_workers=False),
    )

    spec = PpoTrainingSpec.from_training_spec(training_spec)

    assert spec.run.train_batch_size_per_learner == DEFAULT_AUTO_TRAIN_BATCH_SIZE_PER_LEARNER
    assert spec.run.topology.num_remote_workers == 24


def test_ppo_training_spec_from_training_spec_allows_explicit_batch_override() -> None:
    scenario = Scenario(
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
                        "END_DATE": "10/05/2000",
                        "END_TIME": "00:00:00",
                    }
                },
            ),
        ],
        control_interval_sec=300,
    )

    training_spec = TrainingSpec(
        scenario=scenario,
        run=RunConfig(
            experiment_id="exp_training_spec_override",
            run_id="run_training_spec_override",
            output_root="runs/test_training",
        ),
        algorithm=PpoConfig(train_batch_size_per_learner=128),
        topology=DistributedTopology(num_remote_workers=2, create_local_worker=False),
    )

    spec = PpoTrainingSpec.from_training_spec(training_spec)

    assert spec.run.train_batch_size_per_learner == 128


def test_sac_training_spec_from_training_spec_builds_run_and_eval_configs() -> None:
    scenario = Scenario(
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
                        "END_TIME": "01:00:00",
                    }
                },
            ),
        ],
        eval_events=[
            EventSpec(
                event_id="eval_0",
                base_input_file=Path("eval_0.inp"),
                overrides={
                    "options": {
                        "START_DATE": "10/05/2000",
                        "START_TIME": "00:00:00",
                        "END_DATE": "10/05/2000",
                        "END_TIME": "01:00:00",
                    }
                },
            ),
        ],
        control_interval_sec=300,
    )

    training_spec = TrainingSpec(
        scenario=scenario,
        run=RunConfig(
            experiment_id="exp_sac_scenario_api",
            run_id="run_sac_scenario_api",
            output_root="runs/test_training",
        ),
        algorithm=SacConfig(
            actor_learning_rate=1e-4,
            critic_learning_rate=1e-3,
            train_batch_size_per_learner=256,
        ),
        topology=DistributedTopology(num_remote_workers=1, create_local_worker=False),
        training_iterations=5,
        evaluation=EvaluationConfig(interval=2),
        seed=456,
    )

    spec = SacTrainingSpec.from_training_spec(training_spec)

    assert spec.run.context.metadata["seed"] == 456
    assert spec.algo_config_overrides["seed"] == 456
    assert spec.run.context.experiment_id == "exp_sac_scenario_api"
    assert spec.run.context.run_id == "run_sac_scenario_api"
    assert spec.run.context.num_partitions == 1
    assert spec.env_runner_overrides["rollout_fragment_length"] == DEFAULT_SWMM_ROLLOUT_FRAGMENT_LENGTH
    assert spec.env_config["control_interval_sec"] == 300
    assert spec.run.partition_event_configs[0][0]["event_id"] == "train_0"
    assert spec.evaluation_partition_event_configs[0][0]["event_id"] == "eval_0"
    assert spec.evaluation_interval == 2
    assert spec.algo_config_overrides["actor_lr"] == 1e-4
    assert spec.algo_config_overrides["critic_lr"] == 1e-3


def test_compile_training_spec_supports_sac() -> None:
    scenario = Scenario(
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
                        "END_TIME": "01:00:00",
                    }
                },
            ),
        ],
        control_interval_sec=300,
    )

    runtime_spec = compile_training_spec(
        TrainingSpec(
            scenario=scenario,
            run=RunConfig(
                experiment_id="exp_compile_sac",
                run_id="run_compile_sac",
                output_root="runs/test_training",
            ),
            algorithm=SacConfig(),
        )
    )

    assert isinstance(runtime_spec, SacTrainingSpec)
    assert runtime_spec.run.train_batch_size_per_learner == DEFAULT_AUTO_TRAIN_BATCH_SIZE_PER_LEARNER


def test_shared_tune_param_space_tracks_sampling_settings() -> None:
    scenario = Scenario(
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
    )

    runtime_spec = compile_training_spec(
        TrainingSpec(
            scenario=scenario,
            run=RunConfig(
                experiment_id="exp_shared_tune_params",
                run_id="run_shared_tune_params",
                output_root="runs/test_training",
            ),
            algorithm=PpoConfig(train_batch_size_per_learner=4096),
            sampling=SamplingConfig(preserve_episodes=False, fragment_length=48),
        )
    )

    params = _build_shared_tune_param_space(
        runtime_spec,
        initial_checkpoint_path=None,
        initial_checkpoint_iteration=None,
    )

    assert params["train_batch_size_per_learner"] == 4096
    assert params["requested_num_remote_workers"] == 0
    assert params["resolved_num_remote_workers"] == 0
    assert params["create_local_worker"] is True
    assert params["total_rollout_workers"] == 1
    assert params["num_learners"] == 1
    assert params["evaluation_num_env_runners"] == 0
    assert params["preserve_episodes"] is False
    assert params["rollout_fragment_length"] == 48
    assert "env_config" not in params
    assert params["env_config/observation_count"] == 1
    assert params["env_config/control_interval_sec"] == 300


def test_shared_tune_param_space_tracks_force_final_eval_and_step_budget() -> None:
    scenario = Scenario(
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
        eval_events=[
            EventSpec(
                event_id="eval_0",
                base_input_file=Path("eval_0.inp"),
                overrides={
                    "options": {
                        "START_DATE": "10/05/2000",
                        "START_TIME": "00:00:00",
                        "END_DATE": "10/05/2000",
                        "END_TIME": "06:00:00",
                    }
                },
            ),
        ],
        control_interval_sec=300,
    )

    runtime_spec = compile_training_spec(
        TrainingSpec(
            scenario=scenario,
            run=RunConfig(
                experiment_id="exp_force_final_eval",
                run_id="run_force_final_eval",
                output_root="runs/test_training",
            ),
            algorithm=PpoConfig(train_batch_size_per_learner=4096),
            evaluation=EvaluationConfig(
                interval=5,
                num_env_runners=2,
                force_final_evaluation=True,
            ),
            max_env_steps=100_000,
        )
    )

    params = _build_shared_tune_param_space(
        runtime_spec,
        initial_checkpoint_path=None,
        initial_checkpoint_iteration=None,
    )

    assert params["evaluation_num_env_runners"] == 2
    assert params["force_final_evaluation"] is True
    assert params["max_env_steps"] == 100_000


def test_compile_training_spec_supports_ppo() -> None:
    scenario = Scenario(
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
                        "END_TIME": "01:00:00",
                    }
                },
            ),
        ],
        control_interval_sec=300,
    )

    runtime_spec = compile_training_spec(
        TrainingSpec(
            scenario=scenario,
            run=RunConfig(
                experiment_id="exp_compile_ppo",
                run_id="run_compile_ppo",
                output_root="runs/test_training",
            ),
            algorithm=PpoConfig(),
        )
    )

    assert isinstance(runtime_spec, PpoTrainingSpec)


def test_compile_training_spec_supports_generic_rllib_algorithm() -> None:
    scenario = Scenario(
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
                        "END_TIME": "01:00:00",
                    }
                },
            ),
        ],
        control_interval_sec=300,
    )

    runtime_spec = compile_training_spec(
        TrainingSpec(
            scenario=scenario,
            run=RunConfig(
                experiment_id="exp_compile_dqn",
                run_id="run_compile_dqn",
                output_root="runs/test_training",
            ),
            algorithm=RllibAlgorithmConfig(
                algorithm_name="DQN",
                config={"train_batch_size": 128, "gamma": 0.99},
            ),
        )
    )

    assert isinstance(runtime_spec, RllibTrainingSpec)
    assert runtime_spec.algorithm_name == "DQN"
    assert runtime_spec.algo_config_overrides["train_batch_size"] == 128
    assert runtime_spec.algo_config_overrides["gamma"] == 0.99


def test_rllib_backend_config_rejects_invalid_mode() -> None:
    try:
        RllibBackendConfig(mode="bad")
    except ValueError as exc:
        assert "must be 'merge' or 'native'" in str(exc)
    else:
        raise AssertionError("Expected invalid RLlib backend mode to raise ValueError.")


def test_generic_rllib_merge_mode_deep_merges_nested_overrides() -> None:
    scenario = Scenario(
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
                        "END_TIME": "01:00:00",
                    }
                },
            ),
        ],
        eval_events=[
            EventSpec(
                event_id="eval_0",
                base_input_file=Path("eval_0.inp"),
                overrides={
                    "options": {
                        "START_DATE": "10/05/2000",
                        "START_TIME": "00:00:00",
                        "END_DATE": "10/05/2000",
                        "END_TIME": "01:00:00",
                    }
                },
            ),
        ],
        control_interval_sec=300,
    )

    runtime_spec = compile_training_spec(
        TrainingSpec(
            scenario=scenario,
            run=RunConfig(
                experiment_id="exp_compile_dqn_merge",
                run_id="run_compile_dqn_merge",
                output_root="runs/test_training",
            ),
            algorithm=RllibAlgorithmConfig(
                algorithm_name="DQN",
                config={"evaluation_config": {"explore": True}},
            ),
            evaluation=EvaluationConfig(
                interval=5,
                duration=1,
                num_env_runners=1,
                sample_timeout_s=1800.0,
            ),
        )
    )

    assert isinstance(runtime_spec, RllibTrainingSpec)
    algo_config = build_rllib_generic_config(runtime_spec, "runs/test_training/_tmp")
    config_dict = algo_config.to_dict()

    assert config_dict["evaluation_interval"] == 5
    assert config_dict["evaluation_sample_timeout_s"] == 1800.0
    assert config_dict["evaluation_config"]["explore"] is True
    assert config_dict["evaluation_config"]["env_config"]["control_interval_sec"] == 300


def test_generic_rllib_native_mode_ignores_framework_eval_defaults() -> None:
    scenario = Scenario(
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
                        "END_TIME": "01:00:00",
                    }
                },
            ),
        ],
        eval_events=[
            EventSpec(
                event_id="eval_0",
                base_input_file=Path("eval_0.inp"),
                overrides={
                    "options": {
                        "START_DATE": "10/05/2000",
                        "START_TIME": "00:00:00",
                        "END_DATE": "10/05/2000",
                        "END_TIME": "01:00:00",
                    }
                },
            ),
        ],
        control_interval_sec=300,
    )

    runtime_spec = compile_training_spec(
        TrainingSpec(
            scenario=scenario,
            run=RunConfig(
                experiment_id="exp_compile_dqn_native",
                run_id="run_compile_dqn_native",
                output_root="runs/test_training",
            ),
            algorithm=RllibAlgorithmConfig(
                algorithm_name="DQN",
                config={
                    "evaluation_interval": 2,
                    "evaluation_duration": 3,
                    "evaluation_num_env_runners": 1,
                    "evaluation_sample_timeout_s": 900.0,
                },
            ),
            evaluation=EvaluationConfig(interval=5, duration=1, num_env_runners=4),
            sampling=SamplingConfig(preserve_episodes=False, fragment_length=777),
            rllib=RllibBackendConfig(mode="native"),
        )
    )

    assert isinstance(runtime_spec, RllibTrainingSpec)
    assert runtime_spec.rllib_mode == "native"
    assert runtime_spec.evaluation_interval == 2
    assert runtime_spec.evaluation_duration == 3
    assert runtime_spec.evaluation_num_env_runners == 1
    assert runtime_spec.evaluation_sample_timeout_s == 900.0
    assert runtime_spec.env_runner_overrides == {
        "restart_failed_env_runners": True,
        "ignore_env_runner_failures": True,
        "max_num_env_runner_restarts": 1000,
        "delay_between_env_runner_restarts_s": 0.0,
    }

    algo_config = build_rllib_generic_config(runtime_spec, "runs/test_training/_tmp")
    config_dict = algo_config.to_dict()

    assert config_dict["evaluation_interval"] == 2
    assert config_dict["evaluation_duration"] == 3
    assert config_dict["evaluation_sample_timeout_s"] == 900.0
    assert config_dict["rollout_fragment_length"] != 777


@dataclass(frozen=True)
class DummyAlgorithmConfig(AlgorithmSpec):
    algorithm_key: str = field(init=False, default="dummy")


def test_compile_training_spec_rejects_unknown_algorithm_key() -> None:
    scenario = Scenario(
        inp_path="tests/data/astlingen/Astlingen_SWMM.inp",
        observation_spec=[signal.node("T1").depth],
        train_events=[
            EventSpec(event_id="train_0", base_input_file=Path("train_0.inp")),
        ],
        control_interval_sec=300,
    )

    try:
        compile_training_spec(
            TrainingSpec(
                scenario=scenario,
                run=RunConfig(
                    experiment_id="exp_compile_unknown",
                    run_id="run_compile_unknown",
                    output_root="runs/test_training",
                ),
                algorithm=DummyAlgorithmConfig(),
            )
        )
    except NotImplementedError as exc:
        assert "algorithm_key='dummy'" in str(exc)
    else:
        raise AssertionError("Expected compile_training_spec to reject unknown algorithm_key.")
