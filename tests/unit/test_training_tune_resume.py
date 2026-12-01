"""Unit tests for Ray Tune resume discovery helpers."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from swmm_pilot.training.tune_cli import (
    add_tune_training_args,
    resolve_tune_cli_launch_plan,
    validate_tune_training_args,
)
from swmm_pilot.training.tune_resume import (
    infer_checkpoint_iteration,
    infer_run_id_from_trial_dir,
    latest_checkpoint_dir,
    latest_trial_dir,
    resolve_checkpoint_resume_inputs,
    resolve_resume_inputs,
    resolve_resume_trial_dir,
    resolve_tune_launch_plan,
)


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{}", encoding="utf-8")


def test_infer_run_id_from_trial_dir_strips_trial_suffix() -> None:
    assert infer_run_id_from_trial_dir(Path("ppo_variant_20260426_abc12_00000")) == (
        "ppo_variant_20260426"
    )


def test_infer_run_id_from_trial_dir_requires_explicit_when_shape_unknown() -> None:
    with pytest.raises(ValueError, match="Pass --run-id explicitly"):
        infer_run_id_from_trial_dir(Path("trial"))


def test_resolve_resume_inputs_accepts_trial_or_experiment_dir(tmp_path: Path) -> None:
    experiment_dir = tmp_path / "experiment"
    trial_dir = experiment_dir / "ppo_variant_20260426_abc12_00000"
    _touch(trial_dir / "params.json")

    from_trial = resolve_resume_inputs(trial_dir)
    from_experiment = resolve_resume_inputs(experiment_dir)

    assert from_trial.experiment_dir == experiment_dir.resolve()
    assert from_trial.run_id == "ppo_variant_20260426"
    assert from_experiment.experiment_dir == experiment_dir.resolve()
    assert from_experiment.run_id == "ppo_variant_20260426"


def test_resolve_tune_launch_plan_without_resume_uses_explicit_run_id() -> None:
    launch_plan = resolve_tune_launch_plan(
        resume_path=None,
        resume_checkpoint=False,
        explicit_run_id="manual_run",
    )

    assert launch_plan.run_id == "manual_run"
    assert launch_plan.restore_path is None
    assert launch_plan.initial_checkpoint_path is None
    assert launch_plan.initial_checkpoint_iteration is None


def test_resolve_tune_launch_plan_restores_existing_tune_state(tmp_path: Path) -> None:
    experiment_dir = tmp_path / "experiment"
    trial_dir = experiment_dir / "ppo_variant_20260426_abc12_00000"
    _touch(trial_dir / "params.json")

    launch_plan = resolve_tune_launch_plan(
        resume_path=experiment_dir,
        resume_checkpoint=False,
    )

    assert launch_plan.run_id == "ppo_variant_20260426"
    assert launch_plan.restore_path == experiment_dir.resolve()
    assert launch_plan.initial_checkpoint_path is None
    assert launch_plan.initial_checkpoint_iteration is None


def test_resolve_tune_launch_plan_starts_from_latest_checkpoint(tmp_path: Path) -> None:
    trial_dir = tmp_path / "ppo_variant_20260426_abc12_00000"
    _touch(trial_dir / "params.json")
    checkpoint_dir = trial_dir / "rllib_checkpoints" / "checkpoint_iter_000015"
    checkpoint_dir.mkdir(parents=True)

    launch_plan = resolve_tune_launch_plan(
        resume_path=trial_dir,
        resume_checkpoint=True,
    )

    assert launch_plan.run_id == "ppo_variant_20260426"
    assert launch_plan.restore_path is None
    assert launch_plan.initial_checkpoint_path == checkpoint_dir
    assert launch_plan.initial_checkpoint_iteration == 15


def test_latest_trial_dir_requires_params_json(tmp_path: Path) -> None:
    experiment_dir = tmp_path / "experiment"
    (experiment_dir / "not_a_trial").mkdir(parents=True)

    with pytest.raises(FileNotFoundError, match="No Ray Tune trial directories"):
        latest_trial_dir(experiment_dir)


def test_checkpoint_resume_discovers_latest_checkpoint(tmp_path: Path) -> None:
    trial_dir = tmp_path / "ppo_variant_20260426_abc12_00000"
    _touch(trial_dir / "params.json")
    old_checkpoint = trial_dir / "checkpoint_000001"
    new_checkpoint = trial_dir / "rllib_checkpoints" / "checkpoint_iter_000005"
    old_checkpoint.mkdir()
    new_checkpoint.mkdir(parents=True)

    checkpoint_dir, checkpoint_iteration = latest_checkpoint_dir(trial_dir)
    checkpoint_inputs = resolve_checkpoint_resume_inputs(trial_dir)

    assert checkpoint_dir == new_checkpoint
    assert checkpoint_iteration == 5
    assert checkpoint_inputs.trial_dir == trial_dir.resolve()
    assert checkpoint_inputs.checkpoint_dir == new_checkpoint
    assert checkpoint_inputs.checkpoint_iteration == 5
    assert checkpoint_inputs.run_id == "ppo_variant_20260426"
    assert resolve_resume_trial_dir(trial_dir) == trial_dir.resolve()


def test_latest_checkpoint_dir_prefers_iteration_over_mtime(tmp_path: Path) -> None:
    trial_dir = tmp_path / "ppo_variant_20260426_abc12_00000"
    _touch(trial_dir / "params.json")
    low_iteration = trial_dir / "checkpoint_000002"
    high_iteration = trial_dir / "rllib_checkpoints" / "checkpoint_iter_000010"
    low_iteration.mkdir()
    high_iteration.mkdir(parents=True)
    os.utime(low_iteration, (20, 20))
    os.utime(high_iteration, (10, 10))

    checkpoint_dir, checkpoint_iteration = latest_checkpoint_dir(trial_dir)

    assert checkpoint_dir == high_iteration
    assert checkpoint_iteration == 10


def test_infer_checkpoint_iteration_supports_common_names() -> None:
    assert infer_checkpoint_iteration(Path("checkpoint_000003")) == 3
    assert infer_checkpoint_iteration(Path("checkpoint-000004")) == 4
    assert infer_checkpoint_iteration(Path("checkpoint_iter_000005")) == 5
    assert infer_checkpoint_iteration(Path("checkpoint_latest")) is None


def test_tune_cli_helpers_add_and_resolve_standard_args(tmp_path: Path) -> None:
    import argparse

    trial_dir = tmp_path / "ppo_variant_20260426_abc12_00000"
    _touch(trial_dir / "params.json")
    checkpoint_dir = trial_dir / "rllib_checkpoints" / "checkpoint_iter_000004"
    checkpoint_dir.mkdir(parents=True)
    parser = argparse.ArgumentParser()
    add_tune_training_args(parser, default_training_iterations=10)
    args = parser.parse_args(
        [
            "--resume",
            str(trial_dir),
            "--resume-checkpoint",
            "--training-iterations",
            "12",
        ]
    )

    validate_tune_training_args(args, parser)
    launch_plan = resolve_tune_cli_launch_plan(args)

    assert args.training_iterations == 12
    assert launch_plan.run_id == "ppo_variant_20260426"
    assert launch_plan.initial_checkpoint_path == checkpoint_dir
    assert launch_plan.initial_checkpoint_iteration == 4


def test_tune_cli_validation_rejects_checkpoint_without_resume() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    add_tune_training_args(parser, default_training_iterations=10)
    args = parser.parse_args(["--resume-checkpoint"])

    with pytest.raises(SystemExit):
        validate_tune_training_args(args, parser)
