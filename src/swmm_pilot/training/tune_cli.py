"""Common argparse helpers for Ray Tune training scripts."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from .tune_resume import TuneLaunchPlan, resolve_tune_launch_plan


def add_tune_training_args(
    parser: argparse.ArgumentParser,
    *,
    default_training_iterations: int,
) -> None:
    """Add the standard Ray Tune resume and iteration arguments."""
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help=(
            "Resume a Ray Tune run. Pass either an experiment directory or a "
            "trial directory containing params.json."
        ),
    )
    parser.add_argument(
        "--resume-checkpoint",
        action="store_true",
        help=(
            "Start a new Tune run from the latest RLlib checkpoint found in "
            "--resume. Use this to extend a completed run."
        ),
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Run id to use. Inferred from --resume when omitted.",
    )
    parser.add_argument(
        "--training-iterations",
        type=int,
        default=default_training_iterations,
        help="Total target iterations. When resuming, this is the final absolute iteration.",
    )
    parser.add_argument(
        "--resume-errored",
        action="store_true",
        help="Resume trials that Ray marked as errored.",
    )
    parser.add_argument(
        "--restart-errored",
        action="store_true",
        help="Restart trials that Ray marked as errored instead of resuming them.",
    )


def validate_tune_training_args(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
) -> None:
    """Validate the standard Ray Tune training CLI arguments."""
    if args.resume_checkpoint and args.resume is None:
        parser.error("--resume-checkpoint requires --resume")
    if args.resume_errored and args.restart_errored:
        parser.error("--resume-errored and --restart-errored are mutually exclusive")
    if int(args.training_iterations) < 1:
        parser.error("--training-iterations must be >= 1")


def resolve_tune_cli_launch_plan(args: argparse.Namespace | Any) -> TuneLaunchPlan:
    """Resolve common Ray Tune CLI args into one launch plan."""
    return resolve_tune_launch_plan(
        resume_path=args.resume,
        resume_checkpoint=bool(args.resume_checkpoint),
        explicit_run_id=args.run_id,
    )


__all__ = [
    "add_tune_training_args",
    "resolve_tune_cli_launch_plan",
    "validate_tune_training_args",
]
