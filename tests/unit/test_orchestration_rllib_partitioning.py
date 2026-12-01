from __future__ import annotations

"""Unit tests for RLlib execution partitioning and result shaping.

These tests cover deterministic partition assignment, worker-local event-plan
construction, env-config injection for worker-owned events, and the lightweight
execution result summary derived from topology/context metadata.
"""

import json
from pathlib import Path

import pytest
import swmm_pilot.training.rllib_algo_ppo as rllib_algo_ppo
import swmm_pilot.training.rllib_runtime as rllib_runtime

from swmm_pilot.orchestration import ExecutionUnit, RunSpec, SchedulerContext
from swmm_pilot.orchestration.backends.rllib import RllibExecutionAdapter
from swmm_pilot.orchestration.backends.rllib.adapter import (
    prepare_rllib_env_config_for_worker,
)
from swmm_pilot.orchestration.backends.rllib.spec_builder import build_rllib_training_spec_from_run
from swmm_pilot.training import (
    DistributedTopology,
    TrainingRunContext,
    TrainingRunResult,
    TrainingRunSpec,
    assign_partitions_to_workers,
    build_worker_event_plan,
    resolve_partition_compatible_topology,
)
from swmm_pilot.training.specs import default_swmm_rllib_env_runner_overrides
from swmm_pilot.training.rllib_algo_ppo import (
    _build_train_and_eval_env_config,
    PpoTrainingSpec,
    build_tune_resource_request,
    print_rllib_training_preview,
    validate_rllib_ppo_spec,
)
from swmm_pilot.training.rllib_metrics import filter_report_metrics
from swmm_pilot.training.rllib_runtime import (
    _RLLIB_ARTIFACT_PATH_RESERVE,
    _WorkerProgressMonitor,
    _build_local_artifact_pointer_params,
    _get_cumulative_env_steps,
    _get_iteration_env_steps,
    _raise_if_windows_trial_path_too_long,
    _raise_training_samples_missing,
    _save_algo_checkpoint,
    _infer_partition_count,
    _training_samples_available,
    build_training_run_result,
    materialize_training_events_for_trial,
)


def test_distributed_topology_counts_local_worker() -> None:
    # Total rollout workers should include the optional local worker.
    topology = DistributedTopology(num_remote_workers=3, create_local_worker=True)

    assert topology.total_rollout_workers == 4


def test_resolve_partition_compatible_topology_caps_remote_only_workers() -> None:
    topology = resolve_partition_compatible_topology(
        DistributedTopology(num_remote_workers=5, create_local_worker=False),
        train_partition_count=3,
    )

    assert topology.num_remote_workers == 3
    assert topology.create_local_worker is False


def test_resolve_partition_compatible_topology_reserves_one_partition_for_local_worker() -> None:
    topology = resolve_partition_compatible_topology(
        DistributedTopology(num_remote_workers=5, create_local_worker=True),
        train_partition_count=3,
    )

    assert topology.num_remote_workers == 2
    assert topology.total_rollout_workers == 3


def test_training_run_context_normalizes_string_output_root() -> None:
    context = TrainingRunContext(
        experiment_id="exp",
        run_id="run",
        output_root="runs/test_training",
    )

    assert context.output_root == Path("runs/test_training")


def test_default_swmm_rllib_env_runner_overrides_allow_worker_recovery() -> None:
    assert default_swmm_rllib_env_runner_overrides() == {
        "restart_failed_env_runners": True,
        "ignore_env_runner_failures": True,
        "max_num_env_runner_restarts": 1000,
        "delay_between_env_runner_restarts_s": 0.0,
    }


def test_assign_partitions_to_workers_uses_deterministic_stride() -> None:
    # Partition ownership should use stable striding so worker assignment is reproducible.
    assignments = assign_partitions_to_workers(
        num_partitions=5,
        num_workers=2,
        event_ids_by_partition={
            0: ("event_0",),
            1: ("event_1",),
            2: ("event_2",),
            3: ("event_3",),
            4: ("event_4",),
        },
    )

    assert list(assignments[0].owned_partition_indices) == [0, 2, 4]
    assert list(assignments[0].owned_event_ids) == ["event_0", "event_2", "event_4"]
    assert list(assignments[1].owned_partition_indices) == [1, 3]
    assert list(assignments[1].owned_event_ids) == ["event_1", "event_3"]


def test_build_worker_event_plan_flattens_partition_events_per_worker() -> None:
    # Worker event plans should flatten all events owned by a worker into one env payload.
    worker_plan = build_worker_event_plan(
        num_partitions=3,
        num_workers=2,
        partition_event_configs={
            0: (
                {"event_id": "event_0", "inp_path": "event_0.inp"},
                {"event_id": "event_0b", "inp_path": "event_0b.inp"},
            ),
            1: (
                {"event_id": "event_1", "inp_path": "event_1.inp"},
            ),
            2: (
                {
                    "event_id": "event_2",
                    "inp_path": "event_2.inp",
                    "hotstart_path": "event_2.hsf",
                    "forecast_path": "event_2_forecast.csv",
                },
            ),
        },
    )

    assert worker_plan[0]["owned_partition_indices"] == [0, 2]
    assert worker_plan[0]["owned_event_ids"] == ["event_0", "event_0b", "event_2"]
    assert worker_plan[0]["event_map"]["event_2"]["hotstart_path"] == "event_2.hsf"
    assert worker_plan[0]["event_map"]["event_2"]["forecast_path"] == "event_2_forecast.csv"
    assert worker_plan[1]["owned_partition_indices"] == [1]
    assert worker_plan[1]["owned_event_ids"] == ["event_1"]


def test_build_worker_event_plan_preserves_event_payload() -> None:
    # Runtime event details should pass through to SwmmGym without pre-materialization.
    worker_plan = build_worker_event_plan(
        num_partitions=1,
        num_workers=1,
        partition_event_configs={
            0: (
                {
                    "event_id": "event_runtime",
                    "inp_path": "base.inp",
                    "input_overrides": {"options": {"START_DATE": "01/01/2001"}},
                },
            ),
        },
    )

    assert worker_plan[0]["event_map"]["event_runtime"] == {
        "inp_path": "base.inp",
        "input_overrides": {"options": {"START_DATE": "01/01/2001"}},
    }


def test_materialize_training_events_for_trial_writes_scenario_artifacts(tmp_path: Path) -> None:
    # RLlib script runs should expose the event catalog under the Ray trial directory.
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    source_inp = source_dir / "base.inp"
    source_inp.write_text("[OPTIONS]\nSTART_DATE          01/01/2000\n", encoding="utf-8")
    support_file = source_dir / "rain.dat"
    support_file.write_text("rain\n", encoding="utf-8")
    trial_dir = tmp_path / "trial"
    spec = PpoTrainingSpec(
        run=TrainingRunSpec(
            context=TrainingRunContext(
                experiment_id="exp_training_events",
                run_id="run_training_events",
                output_root=tmp_path,
                num_partitions=1,
            ),
            partition_event_configs={
                0: (
                    {
                        "event_id": "event_runtime",
                        "inp_path": str(source_inp),
                        "input_overrides": {"options": {"START_DATE": "01/02/2000"}},
                    },
                ),
            },
        ),
        env_config={"inp_path": str(source_inp)},
    )

    runtime_spec = materialize_training_events_for_trial(spec, str(trial_dir))

    scenario_root = trial_dir / "scenario"
    assert (scenario_root / "inputs" / "base.inp").exists()
    assert (scenario_root / "inputs" / "rain.dat").exists()
    assert (scenario_root / "train_events.json").exists()
    event_catalog = json.loads((scenario_root / "train_events.json").read_text(encoding="utf-8"))
    assert event_catalog["events"][0]["event_id"] == "event_runtime"
    event_cfg = runtime_spec.run.partition_event_configs[0][0]
    assert event_cfg["inp_path"] == str(scenario_root / "inputs" / "base.inp")
    assert event_cfg["input_overrides"]["options"]["START_DATE"] == "01/02/2000"


def test_build_worker_event_plan_supports_worker_index_offset() -> None:
    # RLlib remote workers may start at index 1, so plans must support index offsets.
    worker_plan = build_worker_event_plan(
        num_partitions=2,
        num_workers=2,
        partition_event_configs={
            0: ({"event_id": "event_0", "inp_path": "event_0.inp"},),
            1: ({"event_id": "event_1", "inp_path": "event_1.inp"},),
        },
        worker_index_offset=1,
    )

    assert sorted(worker_plan) == [1, 2]
    assert worker_plan[1]["owned_event_ids"] == ["event_0"]
    assert worker_plan[2]["owned_event_ids"] == ["event_1"]


def test_prepare_rllib_env_config_for_worker_injects_worker_owned_events() -> None:
    # RLlib env config preparation should inject the event payload for the current worker only.
    worker_event_plan = build_worker_event_plan(
        num_partitions=2,
        num_workers=2,
        partition_event_configs={
            0: ({"event_id": "event_0", "inp_path": "event_0.inp"},),
            1: ({"event_id": "event_1", "inp_path": "event_1.inp"},),
        },
    )

    cfg = prepare_rllib_env_config_for_worker(
        {
            "inp_path": "fallback.inp",
            "_worker_event_plan": worker_event_plan,
            "worker_index": 1,
            "vector_index": 0,
        }
    )

    assert cfg["worker_index"] == 1
    assert cfg["env_index"] == 0
    assert cfg["event_order"] == ["event_1"]
    assert cfg["event_map"]["event_1"]["inp_path"] == "event_1.inp"
    assert "_owned_partition_indices" not in cfg


def test_build_train_and_eval_env_config_supports_separate_eval_events() -> None:
    # Evaluation envs should be able to use a held-out event plan distinct from training.
    spec = PpoTrainingSpec(
        run=TrainingRunSpec(
            context=TrainingRunContext(
                experiment_id="exp_train_eval_split",
                run_id="run_train_eval_split",
                output_root=Path("runs/test_training"),
                num_partitions=2,
            ),
            topology=DistributedTopology(num_remote_workers=1, create_local_worker=False),
            partition_event_configs={
                0: ({"event_id": "train_event", "inp_path": "train_event.inp"},),
            },
        ),
        env_config={},
        evaluation_num_env_runners=1,
        evaluation_partition_event_configs={
            0: ({"event_id": "eval_event", "inp_path": "eval_event.inp"},),
        },
    )

    train_env_config, eval_env_config = _build_train_and_eval_env_config(spec, "runs/test_training/trial")

    assert train_env_config["_worker_event_plan"][1]["owned_event_ids"] == ["train_event"]
    assert eval_env_config["_worker_event_plan"][1]["owned_event_ids"] == ["eval_event"]


def test_build_train_and_eval_env_config_routes_local_eval_runner_at_zero() -> None:
    # RLlib local eval envs use worker index 0 when no remote eval runners are requested.
    spec = PpoTrainingSpec(
        run=TrainingRunSpec(
            context=TrainingRunContext(
                experiment_id="exp_local_eval",
                run_id="run_local_eval",
                output_root=Path("runs/test_training"),
                num_partitions=1,
            ),
            topology=DistributedTopology(num_remote_workers=1, create_local_worker=False),
            partition_event_configs={
                0: ({"event_id": "train_event", "inp_path": "train_event.inp"},),
            },
        ),
        env_config={},
        evaluation_num_env_runners=0,
        evaluation_partition_event_configs={
            0: ({"event_id": "eval_event", "inp_path": "eval_event.inp"},),
        },
    )

    _, eval_env_config = _build_train_and_eval_env_config(spec, "runs/test_training/trial")

    assert eval_env_config["_worker_event_plan"][0]["owned_event_ids"] == ["eval_event"]


def test_build_train_and_eval_env_config_routes_all_eval_events_to_eval_runner() -> None:
    # A smaller held-out eval partition should cycle through all eval events on one eval worker.
    spec = PpoTrainingSpec(
        run=TrainingRunSpec(
            context=TrainingRunContext(
                experiment_id="exp_eval_routing",
                run_id="run_eval_routing",
                output_root=Path("runs/test_training"),
                num_partitions=5,
            ),
            topology=DistributedTopology(num_remote_workers=3, create_local_worker=False),
            partition_event_configs={
                0: ({"event_id": "train_event_0", "inp_path": "train_event_0.inp"},),
                1: ({"event_id": "train_event_1", "inp_path": "train_event_1.inp"},),
                2: ({"event_id": "train_event_2", "inp_path": "train_event_2.inp"},),
                3: ({"event_id": "train_event_3", "inp_path": "train_event_3.inp"},),
                4: ({"event_id": "train_event_4", "inp_path": "train_event_4.inp"},),
            },
        ),
        env_config={},
        evaluation_num_env_runners=1,
        evaluation_partition_event_configs={
            0: ({"event_id": "eval_event_0", "inp_path": "eval_event_0.inp"},),
            1: ({"event_id": "eval_event_1", "inp_path": "eval_event_1.inp"},),
        },
    )

    _, eval_env_config = _build_train_and_eval_env_config(spec, "runs/test_training/trial")

    assert eval_env_config["_worker_event_plan"][1]["owned_event_ids"] == [
        "eval_event_0",
        "eval_event_1",
    ]


def test_validate_rllib_ppo_spec_allows_more_train_workers_than_eval_partitions_when_eval_runners_fit() -> None:
    # Eval partition validation should use eval runners, not the training rollout worker count.
    spec = PpoTrainingSpec(
        run=TrainingRunSpec(
            context=TrainingRunContext(
                experiment_id="exp_eval_validation",
                run_id="run_eval_validation",
                output_root=Path("runs/test_training"),
                num_partitions=3,
            ),
            topology=DistributedTopology(num_remote_workers=3, create_local_worker=False),
            partition_event_configs={
                0: ({"event_id": "train_event_0", "inp_path": "train_event_0.inp"},),
                1: ({"event_id": "train_event_1", "inp_path": "train_event_1.inp"},),
                2: ({"event_id": "train_event_2", "inp_path": "train_event_2.inp"},),
            },
        ),
        env_config={},
        evaluation_num_env_runners=2,
        evaluation_partition_event_configs={
            0: ({"event_id": "eval_event_0", "inp_path": "eval_event_0.inp"},),
            1: ({"event_id": "eval_event_1", "inp_path": "eval_event_1.inp"},),
        },
    )

    validate_rllib_ppo_spec(spec, infer_partition_count=_infer_partition_count)


def test_build_tune_resource_request_includes_remote_eval_bundle() -> None:
    # Tune should reserve bundles for RLlib child actors instead of only the trial driver.
    resource_request = build_tune_resource_request(
        PpoTrainingSpec(
            run=TrainingRunSpec(
                context=TrainingRunContext(
                    experiment_id="exp_tune_resources",
                    run_id="run_tune_resources",
                    output_root=Path("runs/test_training"),
                ),
                topology=DistributedTopology(
                    num_remote_workers=0,
                    create_local_worker=True,
                ),
            ),
            env_config={},
            evaluation_interval=1,
            evaluation_num_env_runners=1,
        )
    )

    assert len(resource_request.bundles) >= 2


def test_filter_report_metrics_maps_to_curated_taxonomy() -> None:
    # Tracking output should keep raw RLlib-native keys and phase-scope custom env metrics.
    filtered = filter_report_metrics(
        {
            "training_iteration": 3,
            "time_this_iter_s": 1.5,
            "env_runners": {
                "episode_return_mean": 42.0,
                "episode_len_mean": 12.0,
                "episode_duration_sec_mean": 4.5,
                "num_env_steps_sampled": 120,
                "reward/task_sum": -2.0,
                "control/action_magnitude_sum": 1.5,
                "control/action_change_sum": 0.75,
                "reward/action_penalty_sum": -0.4,
                "reward/action_magnitude_penalty_sum": 0.0,
                "reward/action_change_penalty_sum": -0.4,
            },
            "learners": {
                "default_policy": {
                    "default_optimizer_learning_rate": 3e-4,
                    "vf_explained_var": 0.7,
                }
            },
            "evaluation": {
                "env_runners": {
                    "episode_return_mean": 10.0,
                    "reward/task_sum": -1.0,
                    "reward/action_penalty_sum": -0.2,
                    "reward/action_magnitude_penalty_sum": 0.0,
                    "reward/action_change_penalty_sum": -0.2,
                }
            },
            "timers": {
                "training_iteration": 999.0,
            },
        },
        evaluation_interval=1,
    )

    assert filtered == {
        "training_iteration": 3,
        "time_this_iter_s": 1.5,
        "env_runners/episode_duration_sec_mean": 4.5,
        "env_runners/episode_return_mean": 42.0,
        "env_runners/episode_len_mean": 12.0,
        "env_runners/num_env_steps_sampled": 120,
        "train/reward/task_sum": -2.0,
        "train/control/action_magnitude_sum": 1.5,
        "train/control/action_change_sum": 0.75,
        "train/reward/action_penalty_sum": -0.4,
        "train/reward/action_magnitude_penalty_sum": 0.0,
        "train/reward/action_change_penalty_sum": -0.4,
        "learners/default_policy/default_optimizer_learning_rate": 3e-4,
        "learners/default_policy/vf_explained_var": 0.7,
        "evaluation/env_runners/episode_return_mean": 10.0,
        "val/reward/task_sum": -1.0,
        "val/reward/action_penalty_sum": -0.2,
        "val/reward/action_magnitude_penalty_sum": 0.0,
        "val/reward/action_change_penalty_sum": -0.2,
    }


def test_filter_report_metrics_canonicalizes_alias_metric_keys() -> None:
    # Curated reporting should stay stable when RLlib moves scalar metrics to new containers.
    filtered = filter_report_metrics(
        {
            "training_iteration": 2,
            "sampler_results": {
                "episode_return_mean": 33.0,
                "num_env_steps_sampled_this_iter": 240,
                "episodes_this_iter": 4,
            },
            "learner_results": {
                "default_policy": {
                    "vf_explained_var": 0.55,
                }
            },
        },
        evaluation_interval=1,
    )

    assert filtered == {
        "training_iteration": 2,
        "env_runners/episode_return_mean": 33.0,
        "env_runners/num_env_steps_sampled": 240,
        "env_runners/num_episodes": 4,
        "learners/default_policy/vf_explained_var": 0.55,
    }


def test_filter_report_metrics_suppresses_stale_eval_metrics_between_eval_iterations() -> None:
    # Carried-forward RLlib evaluation fields should not be logged on non-eval iterations.
    filtered = filter_report_metrics(
        {
            "training_iteration": 6,
            "env_runners": {
                "episode_return_mean": 42.0,
            },
            "evaluation": {
                "env_runners": {
                    "episode_return_mean": 10.0,
                    "reward/task_sum": -1.0,
                }
            },
        },
        evaluation_interval=5,
    )

    assert filtered == {
        "training_iteration": 6,
        "env_runners/episode_return_mean": 42.0,
    }


def test_filter_report_metrics_derives_val_aggregates_from_event_metrics() -> None:
    # Event-scoped val metrics should produce explicit phase aggregates for tracking and reports.
    filtered = filter_report_metrics(
        {
            "training_iteration": 5,
            "evaluation": {
                "env_runners": {
                    "event": {
                        "eval_20001025_000": {"cso_volume": 6784.0},
                        "eval_20001015_001": {"cso_volume": 8241.5},
                    }
                }
            },
        },
        evaluation_interval=5,
    )

    assert filtered == {
        "training_iteration": 5,
        "val/event/eval_20001025_000/cso_volume": 6784.0,
        "val/event/eval_20001015_001/cso_volume": 8241.5,
        "val/aggregate/cso_volume_sum": 15025.5,
        "val/aggregate/cso_volume_mean": 7512.75,
        "val/aggregate/cso_volume_min": 6784.0,
        "val/aggregate/cso_volume_max": 8241.5,
        "val/aggregate/num_events": 2,
    }


def test_get_cumulative_env_steps_prefers_lifetime_counter() -> None:
    # Stop-condition step budgets should use the cumulative RLlib env-step counter when available.
    result = {
        "num_env_steps_sampled": 128,
        "env_runners": {
            "num_env_steps_sampled": 64,
            "num_env_steps_sampled_lifetime": 256,
        },
    }

    assert _get_cumulative_env_steps(result) == 256


def test_get_cumulative_env_steps_does_not_substitute_evaluation_or_iteration_steps() -> None:
    result = {
        "env_runners": {"num_env_steps_sampled": 512},
        "evaluation": {"env_runners": {"num_env_steps_sampled_lifetime": 8192}},
        "val/num_env_steps_sampled_total": 8192,
    }

    assert _get_cumulative_env_steps(result) is None
    assert _get_iteration_env_steps(result) == 512
    assert _get_cumulative_env_steps({**result, "timesteps_total": 1024}) == 1024


def test_worker_progress_uses_reported_steps_when_a_budget_is_set(tmp_path, monkeypatch) -> None:
    monitor = _WorkerProgressMonitor(str(tmp_path), total_iterations=1000, max_env_steps=500_000)
    monkeypatch.setattr(monitor, "_read_current_iteration", lambda: 63)
    rows = [{"phase": "train", "lifetime_step_count": 260_000}, {"phase": "eval", "lifetime_step_count": 20_000}]

    assert "waiting for sampled training steps" in monitor._overall_progress_line(rows)
    monitor.update_sampled_env_steps(250_000)
    progress = monitor._overall_progress_line(rows)
    assert "50.0%" in progress
    assert "250,000/500,000 sampled training steps, iter 63" in progress
    monitor.update_sampled_env_steps(None)
    assert monitor._overall_progress_line(rows) == progress

    monitor.update_sampled_env_steps(501_024)
    progress = monitor._overall_progress_line(rows)
    assert "100.0%" in progress
    assert "501,024/500,000" in progress


def test_worker_progress_uses_iterations_without_a_step_budget(tmp_path, monkeypatch) -> None:
    monitor = _WorkerProgressMonitor(str(tmp_path), total_iterations=10)
    monkeypatch.setattr(monitor, "_read_current_iteration", lambda: 3)
    monitor.update_sampled_env_steps(250_000)

    progress = monitor._overall_progress_line([{"phase": "train", "progress_fraction": 0.5}])
    assert "25.0%" in progress
    assert "iter 3/10, in-iter  50.0%" in progress


def test_get_iteration_env_steps_prefers_iteration_counter() -> None:
    # Timeout detection needs per-iteration samples, not the lifetime counter.
    result = {
        "num_env_steps_sampled_lifetime": 4096,
        "env_runners": {
            "num_env_steps_sampled": 512,
            "num_env_steps_sampled_lifetime": 8192,
        },
    }

    assert _get_iteration_env_steps(result) == 512


def test_get_cumulative_env_steps_accepts_flattened_env_runner_metrics() -> None:
    # Newer RLlib releases can flatten env-runner metrics into slash-delimited keys.
    result = {
        "env_runners/num_env_steps_sampled": 64,
        "env_runners/num_env_steps_sampled_lifetime": 256,
    }

    assert _get_cumulative_env_steps(result) == 256


def test_get_cumulative_env_steps_accepts_future_alias_metrics() -> None:
    # Future RLlib releases may expose cumulative totals under different scalar names.
    result = {
        "sampler_results/num_env_steps_sampled_total": 1024,
    }

    assert _get_cumulative_env_steps(result) == 1024


def test_get_iteration_env_steps_accepts_future_alias_metrics() -> None:
    # Timeout detection should accept per-iteration aliases from newer RLlib releases.
    result = {
        "sampler_results/num_env_steps_sampled_this_iter": 384,
    }

    assert _get_iteration_env_steps(result) == 384


def test_get_iteration_env_steps_skips_nan_and_uses_finite_fallback() -> None:
    # Parallel evaluation can surface NaN in one RLlib progress field while another
    # valid sampled-step counter is still present for the same iteration.
    result = {
        "env_runners/num_env_steps_sampled": float("nan"),
        "sampler_results/num_env_steps_sampled_this_iter": 384,
    }

    assert _get_iteration_env_steps(result) == 384


def test_training_samples_available_rejects_runtime_only_result() -> None:
    result = {
        "training_iteration": 5,
        "time_this_iter_s": 70.5,
        "time_total_s": 352.0,
    }

    assert not _training_samples_available(result)


def test_raise_training_samples_missing_reports_failed_iteration() -> None:
    with pytest.raises(RuntimeError, match=r"no sampled environment steps \(iteration 5\)"):
        _raise_training_samples_missing(iteration=5)


def test_training_samples_available_accepts_sampled_result() -> None:
    # Normal training results should continue through Tune reporting.
    assert _training_samples_available(
        {"env_runners": {"num_env_steps_sampled": 8192}},
    )


def test_training_samples_available_accepts_cumulative_result_without_iteration_counter() -> None:
    # Some RLlib releases report only the cumulative env-step counter.
    assert _training_samples_available(
        {"env_runners/num_env_steps_sampled_lifetime": 8192},
    )


def test_training_samples_available_prefers_lifetime_progress_over_bad_iter_counter() -> None:
    # Parallel eval can leave a per-iteration counter non-finite even though the
    # authoritative lifetime env-step counter clearly advanced.
    assert _training_samples_available(
        {
            "env_runners/num_env_steps_sampled": float("nan"),
            "env_runners/num_env_steps_sampled_lifetime": 8192,
        },
        previous_cumulative_env_steps=4096,
    )


def test_training_samples_available_accepts_agent_step_progress() -> None:
    # Even if env-step counters move, positive agent-step counters still prove the env ran.
    assert _training_samples_available(
        {"sampler_results/num_agent_steps_sampled_this_iter": 8192},
    )


def test_training_samples_available_accepts_runtime_status_progress(tmp_path: Path) -> None:
    # Worker heartbeat files should rescue valid training iterations when RLlib omits step counters.
    status_dir = tmp_path / "trial" / "artifacts" / "train" / "runtime_status"
    status_dir.mkdir(parents=True)
    (status_dir / "w0_env0.json").write_text(
        json.dumps({"worker_index": 0, "lifetime_step_count": 890}),
        encoding="utf-8",
    )

    assert _training_samples_available(
        {"training_iteration": 1},
        trial_dir=tmp_path / "trial",
    )


def test_training_samples_available_requires_new_runtime_status_progress(
    tmp_path: Path,
) -> None:
    # Heartbeat fallbacks should only pass when sampled-step totals advance.
    status_dir = tmp_path / "trial" / "artifacts" / "train" / "runtime_status"
    status_dir.mkdir(parents=True)
    (status_dir / "w0_env0.json").write_text(
        json.dumps({"worker_index": 0, "lifetime_step_count": 890}),
        encoding="utf-8",
    )

    assert not _training_samples_available(
        {"training_iteration": 2},
        previous_runtime_status_steps=890,
        trial_dir=tmp_path / "trial",
    )


def test_build_local_artifact_pointer_params_includes_viewer_commands(tmp_path: Path) -> None:
    # Trial-local artifact pointers should include viewer launch commands for discovered episodes.
    trial_dir = tmp_path / "trial"
    train_base = trial_dir / "artifacts" / "train" / "worker0_env0_ep0_eventtrain"
    eval_base = trial_dir / "artifacts" / "eval" / "worker0_env0_ep0_eventeval"
    train_base.parent.mkdir(parents=True)
    eval_base.parent.mkdir(parents=True)
    train_base.with_suffix(".inp").write_text("inp", encoding="utf-8")
    train_base.with_suffix(".out").write_text("out", encoding="utf-8")
    eval_base.with_suffix(".inp").write_text("inp", encoding="utf-8")
    eval_base.with_suffix(".out").write_text("out", encoding="utf-8")
    (trial_dir / "progress.csv").write_text("col\n", encoding="utf-8")

    pointers = _build_local_artifact_pointer_params(str(trial_dir))

    assert pointers["pointer/local_trial_dir"] == str(trial_dir.resolve())
    assert pointers["pointer/local_train_artifact_dir"] == str((trial_dir / "artifacts" / "train").resolve())
    assert pointers["pointer/local_eval_artifact_dir"] == str((trial_dir / "artifacts" / "eval").resolve())
    assert pointers["pointer/local_progress_csv"] == str((trial_dir / "progress.csv").resolve())
    assert pointers["pointer/viewer_command_template"] == (
        'python -m swmm_pilot.viewer --episode-path "<episode-base-path>" --mode mp4'
    )
    assert pointers["pointer/python_viewer_command_template"] == (
        'python -m swmm_pilot.viewer --episode-path "<episode-base-path>" --mode mp4'
    )
    assert pointers["pointer/train_viewer_episode_path"] == str(train_base.resolve())
    assert pointers["pointer/eval_viewer_episode_path"] == str(eval_base.resolve())
    assert pointers["pointer/train_viewer_command"].endswith(
        f'--episode-path "{train_base.resolve()}" --mode mp4'
    )
    assert pointers["pointer/eval_viewer_command"].endswith(
        f'--episode-path "{eval_base.resolve()}" --mode mp4'
    )


def test_windows_trial_path_guard_rejects_too_long_projected_path() -> None:
    # Windows path protection should fail early instead of silently changing run ids.
    output_root = Path("runs")
    experiment_id = "exp_path_budget"
    run_id = "run_" + ("very_long_name_" * 8)
    spec = PpoTrainingSpec(
        run=TrainingRunSpec(
            context=TrainingRunContext(
                experiment_id=experiment_id,
                run_id=run_id,
                output_root=output_root,
            ),
            topology=DistributedTopology(),
        ),
        env_config={},
    )
    base_len = len(str((output_root / experiment_id).resolve()))
    path_limit = base_len + 1 + _RLLIB_ARTIFACT_PATH_RESERVE + 12

    with pytest.raises(OSError, match="Ray trial path is too long"):
        _raise_if_windows_trial_path_too_long(
            spec,
            f"{run_id}_abcde",
            path_limit=path_limit,
        )


@pytest.mark.parametrize(
    ("num_partitions", "num_workers"),
    [
        # Reject missing partitions.
        (0, 1),
        # Reject missing workers.
        (1, 0),
    ],
)
def test_assign_partitions_to_workers_rejects_invalid_counts(num_partitions: int, num_workers: int) -> None:
    # Invalid partition/worker counts should fail fast instead of building partial assignments.
    with pytest.raises(ValueError):
        assign_partitions_to_workers(num_partitions=num_partitions, num_workers=num_workers)


def test_build_training_run_result_reflects_context_and_topology() -> None:
    # Execution result summaries should preserve the run identity and resolved rollout count.
    spec = TrainingRunSpec(
        context=TrainingRunContext(
            experiment_id="exp_train",
            run_id="run_train",
            output_root=Path("runs/test_training"),
            num_partitions=3,
            scheduler_job_id="123",
            scheduler_task_id="7",
        ),
        topology=DistributedTopology(num_remote_workers=2, create_local_worker=True),
    )

    result = build_training_run_result(
        PpoTrainingSpec(
            run=spec,
            env_config={},
        )
    )

    assert result.experiment_id == "exp_train"
    assert result.run_id == "run_train"
    assert result.backend_name == "rllib"
    assert result.total_rollout_workers == 3
    assert result.partition_count == 3


def test_print_rllib_training_preview_outputs_sections(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    # Preview printing should centralize setup, action, and worker-routing diagnostics.
    monkeypatch.setattr(
        rllib_algo_ppo,
        "preview_decoded_action",
        lambda env_config, **kwargs: {"decoded": True},
    )
    spec = PpoTrainingSpec(
        run=TrainingRunSpec(
            context=TrainingRunContext(
                experiment_id="exp_preview",
                run_id="run_preview",
                output_root=tmp_path,
                num_partitions=1,
            ),
            topology=DistributedTopology(num_remote_workers=1, create_local_worker=False),
            partition_event_configs={0: ({"event_id": "event_0"},)},
        ),
        env_config={},
    )

    print_rllib_training_preview(
        spec,
        label="preview",
        extra={"custom_value": "kept"},
    )

    output = capsys.readouterr().out
    assert "preview_setup" in output
    assert "preview_action_preview" in output
    assert "preview_worker_event_plan" in output
    assert "custom_value" in output
    assert "decoded" in output
    assert "event_0" in output


def test_build_rllib_training_spec_from_run_translates_execution_units(tmp_path: Path) -> None:
    # The orchestration adapter bridge should turn resolved execution units into RLlib event partitions.
    scheduler_context = SchedulerContext(
        scheduler_name="local",
        partition_index=1,
        num_partitions=4,
        scheduler_job_id="job-123",
        scheduler_task_id="task-7",
    )
    run_spec = RunSpec(
        experiment_id="exp_rllib_bridge",
        events=[],
        env_config={"max_steps": 2},
        backend="rllib",
        backend_config={
            "output_root": str(tmp_path),
            "event_partitions": 2,
            "num_remote_workers": 1,
            "create_local_worker": False,
            "training_iterations": 3,
            "evaluation_interval": 0,
        },
        metadata={"purpose": "unit-test"},
    )
    units = [
        ExecutionUnit(
            experiment_id="exp_rllib_bridge",
            run_id="run_rllib_bridge",
            event_id=f"event_{index}",
            resolved_input_file=tmp_path / f"event_{index}.inp",
            work_dir=tmp_path / f"event_{index}",
            env_config={},
            backend="rllib",
            backend_config={},
            scheduler_context=scheduler_context,
            event_metadata={"hotstart_path": tmp_path / f"event_{index}.hsf"},
        )
        for index in range(3)
    ]

    training_spec = build_rllib_training_spec_from_run(
        spec=run_spec,
        run_id="run_rllib_bridge",
        scheduler_context=scheduler_context,
        execution_units=units,
    )

    assert training_spec.run.context.experiment_id == "exp_rllib_bridge"
    assert training_spec.run.context.run_id == "run_rllib_bridge"
    assert training_spec.run.context.output_root == tmp_path
    assert training_spec.run.context.partition_index == 1
    assert training_spec.run.context.num_partitions == 2
    assert training_spec.run.context.metadata["scheduler_num_partitions"] == 4
    assert training_spec.run.training_iterations == 3
    assert training_spec.run.topology.num_remote_workers == 1
    assert training_spec.run.topology.create_local_worker is False
    assert training_spec.evaluation_interval == 0
    assert training_spec.env_config["inp_path"] == str(tmp_path / "event_0.inp")
    assert [item["event_id"] for item in training_spec.run.partition_event_configs[0]] == [
        "event_0",
        "event_2",
    ]
    assert [item["event_id"] for item in training_spec.run.partition_event_configs[1]] == [
        "event_1",
    ]
    assert training_spec.run.partition_event_configs[0][0]["hotstart_path"] == str(
        tmp_path / "event_0.hsf"
    )


def test_build_rllib_training_spec_from_run_caps_remote_workers_to_partitions(
    tmp_path: Path,
) -> None:
    scheduler_context = SchedulerContext(
        scheduler_name="local",
        partition_index=0,
        num_partitions=2,
    )
    run_spec = RunSpec(
        experiment_id="exp_rllib_bridge",
        events=[],
        env_config={},
        backend="rllib",
        backend_config={
            "output_root": str(tmp_path),
            "event_partitions": 2,
            "num_remote_workers": 5,
            "create_local_worker": False,
            "training_iterations": 1,
            "evaluation_interval": 0,
        },
    )
    units = [
        ExecutionUnit(
            experiment_id="exp_rllib_bridge",
            run_id="run_rllib_bridge",
            event_id=f"event_{index}",
            resolved_input_file=tmp_path / f"event_{index}.inp",
            work_dir=tmp_path / f"event_{index}",
            env_config={},
            backend="rllib",
            backend_config={},
            scheduler_context=scheduler_context,
            event_metadata={},
        )
        for index in range(3)
    ]

    training_spec = build_rllib_training_spec_from_run(
        spec=run_spec,
        run_id="run_rllib_bridge",
        scheduler_context=scheduler_context,
        execution_units=units,
    )

    assert training_spec.run.context.num_partitions == 2
    assert training_spec.run.topology.num_remote_workers == 2
    assert training_spec.run.context.metadata["requested_num_remote_workers"] == 5
    assert training_spec.run.context.metadata["resolved_num_remote_workers"] == 2


def test_rllib_execution_adapter_uses_orchestration_protocol(tmp_path: Path) -> None:
    # RllibExecutionAdapter should be callable through the same protocol as other backends.
    scheduler_context = SchedulerContext.local_default(hostname="test-host")
    run_spec = RunSpec(
        experiment_id="exp_rllib_execute",
        events=[],
        backend="rllib",
        backend_config={
            "output_root": str(tmp_path),
            "training_iterations": 1,
        },
    )
    unit = ExecutionUnit(
        experiment_id="exp_rllib_execute",
        run_id="run_rllib_execute",
        event_id="event_0",
        resolved_input_file=tmp_path / "event_0.inp",
        work_dir=tmp_path / "event_0",
        env_config={},
        backend="rllib",
        backend_config={},
        scheduler_context=scheduler_context,
    )

    class TestRllibExecutionAdapter(RllibExecutionAdapter):
        def run_training_spec(self, spec: PpoTrainingSpec) -> tuple[dict, TrainingRunResult]:
            assert spec.run.context.run_id == "run_rllib_execute"
            return {"fit_called": True}, build_training_run_result(spec)

    result = TestRllibExecutionAdapter().execute(
        spec=run_spec,
        run_id="run_rllib_execute",
        scheduler_context=scheduler_context,
        execution_units=[unit],
    )

    assert result.backend_name == "rllib"
    assert result.output_dir == str(tmp_path / "run_rllib_execute")
    assert result.raw_result == {"fit_called": True}
    assert result.metadata["run_id"] == "run_rllib_execute"
    assert result.metadata["partition_event_count"] == 1


def test_save_algo_checkpoint_creates_target_directory(monkeypatch: pytest.MonkeyPatch) -> None:
    # RLlib save_to_path expects its target directory to exist on Windows.
    checkpoint_parent = Path("tests/_runtime_tmp/rllib_checkpoint_unit/checkpoint_parent").resolve()

    class FakeAlgo:
        saved_path: Path | None = None

        def save_to_path(self, path: str | Path) -> str:
            self.saved_path = Path(path)
            assert self.saved_path.exists()
            (self.saved_path / "rllib_checkpoint.json").write_text("{}", encoding="utf-8")
            return str(self.saved_path)

    def _mkdtemp(prefix: str) -> str:
        del prefix
        checkpoint_parent.mkdir(parents=True, exist_ok=True)
        return str(checkpoint_parent)

    monkeypatch.setattr(
        rllib_runtime.tempfile,
        "mkdtemp",
        _mkdtemp,
    )

    algo = FakeAlgo()
    checkpoint = _save_algo_checkpoint(algo, "ignored_trial_dir", 5)

    assert algo.saved_path == checkpoint_parent / "ckpt"
    assert checkpoint.get_metadata()["training_iteration"] == 5
    with checkpoint.as_directory() as checkpoint_dir:
        assert (Path(checkpoint_dir) / "rllib_checkpoint.json").exists()
