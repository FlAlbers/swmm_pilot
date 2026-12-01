from __future__ import annotations

import json
from pathlib import Path

from swmm_pilot.reporting import ReportBlockSpec, build_run_report, write_run_manifest
from swmm_pilot.reporting.report_loaders import load_run_manifest, load_run_summary_data


def test_run_manifest_and_summary_support_algo_specific_model_details(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    run_root.mkdir()
    (run_root / "progress.csv").write_text("training_iteration\n7\n", encoding="utf-8")

    write_run_manifest(
        run_root,
        algorithm="RLlib SAC",
        run_type="rllib_sac",
        experiment_id="exp_sac_report",
        run_id="run_sac_report",
        framework="torch",
        model_hidden_layers=(256, 256),
        model_activation="relu",
        model_details={
            "actor_network": {"hidden_layers": [256, 256], "activation": "relu"},
            "critic_network": {"hidden_layers": [256, 256], "activation": "relu"},
        },
        training={
            "training_iterations": 40,
            "train_batch_size_per_learner": 1024,
            "tau": 0.005,
            "actor_lr": 1e-4,
            "critic_lr": 1e-3,
        },
        env_config={"control_interval_sec": 300},
    )

    manifest = load_run_manifest(run_root)
    summary = load_run_summary_data(run_root, manifest)

    assert summary.algorithm == "RLlib SAC"
    assert summary.model_hidden_layers == [256, 256]
    assert summary.model_activation == "relu"
    assert summary.model_details["actor_network"]["activation"] == "relu"
    assert summary.model_details["critic_network"]["hidden_layers"] == [256, 256]
    assert summary.training_iterations_target == 40
    assert summary.training_iteration_last == 7
    assert summary.train_batch_size_per_learner == 1024
    assert summary.training_details["tau"] == 0.005
    assert summary.training_details["actor_lr"] == 1e-4
    assert summary.training_details["critic_lr"] == 1e-3
    assert summary.control_interval_sec == 300


def test_run_manifest_summary_preserves_normalized_observation_rows(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    run_root.mkdir()

    write_run_manifest(
        run_root,
        algorithm="RLlib PPO",
        run_type="rllib_ppo",
        experiment_id="exp_obs_report",
        run_id="run_obs_report",
        env_config={"control_interval_sec": 300},
        metadata={
            "observation_spec_rows": [
                {
                    "domain": "node",
                    "id": "T1",
                    "attributes": "depth",
                    "feature_label": "T1_depth_fraction",
                    "source": "node.T1.depth",
                    "transform": "affine",
                    "scale": "5.0",
                    "center": "0.0",
                    "clip": "[0.0, 2.0]",
                }
            ]
        },
    )

    manifest = load_run_manifest(run_root)
    summary = load_run_summary_data(run_root, manifest)

    assert summary.observation_spec_rows[0]["feature_label"] == "T1_depth_fraction"
    assert summary.observation_spec_rows[0]["transform"] == "affine"
    assert summary.observation_spec_rows[0]["scale"] == "5.0"


def test_build_run_report_writes_reward_and_eval_overview_sections(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    eval_dir = run_root / "artifacts" / "eval"
    scenario_dir = run_root / "scenario"
    eval_dir.mkdir(parents=True)
    scenario_dir.mkdir(parents=True)

    (run_root / "progress.csv").write_text("training_iteration\n5\n", encoding="utf-8")
    (run_root / "result.json").write_text(
        json.dumps(
            {
                "training_iteration": 5,
                "checkpoint_dir_name": "checkpoint_000005",
                "val/aggregate/cso_volume_sum": 12.5,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (scenario_dir / "eval_events.json").write_text(
        json.dumps(
            {
                "events": [
                    {
                        "event_id": "eval_event_001",
                        "input_overrides": {
                            "options": {
                                "START_DATE": "01/01/2000",
                                "START_TIME": "00:00:00",
                                "END_DATE": "01/01/2000",
                                "END_TIME": "00:10:00",
                            }
                        },
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (eval_dir / "iter0005_eval_event_001.csv").write_text(
        "\n".join(
            [
                "swmm_time,total_flood_vol,precip_mmph",
                "2000-01-01 00:00:00,0.0,6.0",
                "2000-01-01 00:05:00,2.5,12.0",
                "2000-01-01 00:10:00,5.0,0.0",
            ]
        ),
        encoding="utf-8",
    )

    write_run_manifest(
        run_root,
        algorithm="RLlib PPO",
        run_type="rllib_ppo",
        experiment_id="exp_report",
        run_id="run_report",
        framework="torch",
        model_hidden_layers=(128, 128),
        model_activation="relu",
        training={
            "training_iterations": 40,
            "train_batch_size_per_learner": 1024,
            "minibatch_size": 512,
            "num_epochs": 5,
        },
        env_config={"control_interval_sec": 300},
        reward_mode="custom",
        reward_scale=1000.0,
        action_settings={
            "V2": {
                "asset_type": "orifice",
                "control_field": "setting",
                "action_mode": "discrete",
                "bounds": [0.0, 1.0],
                "discrete_values": [0.1, 0.5, 1.0],
            }
        },
        metadata={
            "report_reward_terms": [
                "Base reward tracks negative CSO-volume delta.",
                "Action-change penalty weight = 0.001.",
            ]
        },
    )

    report_path = build_run_report(run_root)
    report_text = report_path.read_text(encoding="utf-8")

    assert "## Reward Summary" in report_text
    assert "## Eval Event Overview" in report_text
    assert "Action-change penalty weight = 0.001." in report_text
    assert (run_root / "report" / "data" / "eval_event_overview.csv").exists()
    assert (run_root / "report" / "plots" / "eval_event_overview_bars.png").exists()


def test_build_run_report_handles_missing_eval_event_csvs_gracefully(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    scenario_dir = run_root / "scenario"
    scenario_dir.mkdir(parents=True)

    (run_root / "progress.csv").write_text("training_iteration\n5\n", encoding="utf-8")
    (scenario_dir / "eval_events.json").write_text(
        json.dumps(
            {
                "events": [
                    {
                        "event_id": "eval_event_missing",
                        "input_overrides": {
                            "options": {
                                "START_DATE": "01/01/2000",
                                "START_TIME": "00:00:00",
                                "END_DATE": "01/01/2000",
                                "END_TIME": "00:10:00",
                            }
                        },
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    write_run_manifest(
        run_root,
        algorithm="RLlib PPO",
        run_type="rllib_ppo",
        experiment_id="exp_report_missing_eval",
        run_id="run_report_missing_eval",
        framework="torch",
        training={"training_iterations": 5},
        env_config={"control_interval_sec": 300},
    )

    report_path = build_run_report(run_root)
    report_text = report_path.read_text(encoding="utf-8")

    assert "## Eval Event Overview" in report_text
    assert "No usable eval event artifacts were found." in report_text
    assert "eval_event_missing" in report_text


def test_build_run_report_supports_multiple_named_metric_trajectories(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    run_root.mkdir()
    (run_root / "progress.csv").write_text("training_iteration\n5\n", encoding="utf-8")
    (run_root / "result.json").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "training_iteration": 1,
                        "checkpoint_dir_name": "checkpoint_000001",
                        "train/aggregate/cso_volume_sum": 20.0,
                        "val/aggregate/cso_volume_sum": 18.0,
                    }
                ),
                json.dumps(
                    {
                        "training_iteration": 2,
                        "checkpoint_dir_name": "checkpoint_000002",
                        "train/aggregate/cso_volume_sum": 15.0,
                        "val/aggregate/cso_volume_sum": 14.0,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    write_run_manifest(
        run_root,
        algorithm="RLlib PPO",
        run_type="rllib_ppo",
        experiment_id="exp_metric_trajectories",
        run_id="run_metric_trajectories",
        framework="torch",
        training={"training_iterations": 2},
        env_config={"control_interval_sec": 300},
    )

    report_path = build_run_report(
        run_root,
        blocks=[
            ReportBlockSpec(
                "metric_trajectory",
                {
                    "metric": "train/aggregate/cso_volume_sum",
                    "section_title": "Training - CSO-Volume",
                    "output_stem": "training_cso_volume",
                    "plot_title": "Training - CSO-Volume",
                },
            ),
            ReportBlockSpec(
                "metric_trajectory",
                {
                    "metric": "val/aggregate/cso_volume_sum",
                    "section_title": "Validation - CSO-Volume",
                    "output_stem": "validation_cso_volume",
                    "plot_title": "Validation - CSO-Volume",
                },
            ),
        ],
    )
    report_text = report_path.read_text(encoding="utf-8")

    assert "## Training - CSO-Volume" in report_text
    assert "## Validation - CSO-Volume" in report_text
    assert (run_root / "report" / "data" / "training_cso_volume.csv").exists()
    assert (run_root / "report" / "data" / "validation_cso_volume.csv").exists()
    assert (run_root / "report" / "plots" / "training_cso_volume.png").exists()
    assert (run_root / "report" / "plots" / "validation_cso_volume.png").exists()
