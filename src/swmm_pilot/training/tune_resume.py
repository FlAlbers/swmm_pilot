"""Generic Ray Tune resume and checkpoint discovery helpers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TuneResumeInputs:
    """Resolved inputs for resuming a Ray Tune experiment."""

    experiment_dir: Path
    run_id: str


@dataclass(frozen=True)
class TuneCheckpointInputs:
    """Resolved inputs for starting a new run from a Tune checkpoint."""

    trial_dir: Path
    checkpoint_dir: Path
    checkpoint_iteration: int | None
    run_id: str


@dataclass(frozen=True)
class TuneLaunchPlan:
    """Resolved launch inputs for one Ray Tune training script."""

    run_id: str | None
    restore_path: Path | None
    initial_checkpoint_path: Path | None
    initial_checkpoint_iteration: int | None


def infer_run_id_from_trial_dir(path: Path) -> str:
    """Infer the script run id from a Ray Tune trial directory name."""
    parts = path.name.rsplit("_", 2)
    if len(parts) < 3:
        raise ValueError(
            f"Could not infer run id from trial directory name: {path.name!r}. "
            "Pass --run-id explicitly."
        )
    return parts[0]


def latest_trial_dir(experiment_dir: Path) -> Path:
    """Return the newest trial directory under a Ray Tune experiment directory."""
    trial_dirs = [
        child
        for child in experiment_dir.iterdir()
        if child.is_dir() and (child / "params.json").exists()
    ]
    if not trial_dirs:
        raise FileNotFoundError(
            f"No Ray Tune trial directories with params.json found under {experiment_dir}"
        )
    return max(trial_dirs, key=lambda path: path.stat().st_mtime)


def resolve_resume_inputs(
    resume_path: Path,
    explicit_run_id: str | None = None,
) -> TuneResumeInputs:
    """Resolve a user resume path into the Tune experiment dir and run id."""
    resume_path = resume_path.resolve()
    if (resume_path / "params.json").exists():
        trial_dir = resume_path
        experiment_dir = resume_path.parent
    else:
        experiment_dir = resume_path
        trial_dir = latest_trial_dir(experiment_dir)
    run_id = explicit_run_id or infer_run_id_from_trial_dir(trial_dir)
    return TuneResumeInputs(experiment_dir=experiment_dir, run_id=run_id)


def resolve_resume_trial_dir(resume_path: Path) -> Path:
    """Resolve a resume path into a concrete Ray Tune trial directory."""
    resume_path = resume_path.resolve()
    if (resume_path / "params.json").exists():
        return resume_path
    return latest_trial_dir(resume_path)


def infer_checkpoint_iteration(path: Path) -> int | None:
    """Infer the training iteration from a checkpoint directory name."""
    match = re.search(r"iter_(\d+)", path.name)
    if match:
        return int(match.group(1))
    match = re.search(r"checkpoint[_-](\d+)", path.name)
    if match:
        return int(match.group(1))
    return None


def latest_checkpoint_dir(trial_dir: Path) -> tuple[Path, int | None]:
    """Return the latest checkpoint directory under a Ray Tune trial directory."""
    candidates: list[Path] = []
    rllib_checkpoint_root = trial_dir / "rllib_checkpoints"
    if rllib_checkpoint_root.exists():
        candidates.extend(
            child for child in rllib_checkpoint_root.iterdir() if child.is_dir()
        )
    candidates.extend(
        child
        for child in trial_dir.iterdir()
        if child.is_dir() and child.name.startswith("checkpoint")
    )
    if not candidates:
        raise FileNotFoundError(f"No checkpoints found under {trial_dir}")
    checkpoint_dir = max(candidates, key=_checkpoint_sort_key)
    return checkpoint_dir, infer_checkpoint_iteration(checkpoint_dir)


def _checkpoint_sort_key(path: Path) -> tuple[bool, int, float]:
    """Prefer explicit Tune/RLlib iteration numbers, falling back to mtime."""
    iteration = infer_checkpoint_iteration(path)
    return (
        iteration is not None,
        iteration if iteration is not None else -1,
        path.stat().st_mtime,
    )


def resolve_checkpoint_resume_inputs(
    resume_path: Path,
    explicit_run_id: str | None = None,
) -> TuneCheckpointInputs:
    """Resolve a resume path into a trial dir, latest checkpoint, and run id."""
    trial_dir = resolve_resume_trial_dir(resume_path)
    checkpoint_dir, checkpoint_iteration = latest_checkpoint_dir(trial_dir)
    run_id = explicit_run_id or infer_run_id_from_trial_dir(trial_dir)
    return TuneCheckpointInputs(
        trial_dir=trial_dir,
        checkpoint_dir=checkpoint_dir,
        checkpoint_iteration=checkpoint_iteration,
        run_id=run_id,
    )


def resolve_tune_launch_plan(
    *,
    resume_path: Path | None,
    resume_checkpoint: bool,
    explicit_run_id: str | None = None,
) -> TuneLaunchPlan:
    """Resolve common Ray Tune resume flags into one launch plan."""
    if resume_path is None:
        return TuneLaunchPlan(
            run_id=explicit_run_id,
            restore_path=None,
            initial_checkpoint_path=None,
            initial_checkpoint_iteration=None,
        )

    if resume_checkpoint:
        checkpoint_inputs = resolve_checkpoint_resume_inputs(resume_path, explicit_run_id)
        return TuneLaunchPlan(
            run_id=checkpoint_inputs.run_id,
            restore_path=None,
            initial_checkpoint_path=checkpoint_inputs.checkpoint_dir,
            initial_checkpoint_iteration=checkpoint_inputs.checkpoint_iteration,
        )

    resume_inputs = resolve_resume_inputs(resume_path, explicit_run_id)
    return TuneLaunchPlan(
        run_id=resume_inputs.run_id,
        restore_path=resume_inputs.experiment_dir,
        initial_checkpoint_path=None,
        initial_checkpoint_iteration=None,
    )


__all__ = [
    "TuneCheckpointInputs",
    "TuneLaunchPlan",
    "TuneResumeInputs",
    "infer_checkpoint_iteration",
    "infer_run_id_from_trial_dir",
    "latest_checkpoint_dir",
    "latest_trial_dir",
    "resolve_checkpoint_resume_inputs",
    "resolve_resume_inputs",
    "resolve_resume_trial_dir",
    "resolve_tune_launch_plan",
]
