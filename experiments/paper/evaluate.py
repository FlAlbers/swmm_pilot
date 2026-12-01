"""Evaluate a trusted, validation-selected checkpoint on a fixed paper split."""

import argparse
import json
from pathlib import Path

from .configuration import PRESET_NAMES, load_preset, training_experiment_id
from .execution import CheckpointPolicy, execute
from .assets import verify_assets
from .select_checkpoint import SELECTION_FILENAME


DEFAULT_TRAINING_RUN_IDS = {
    "astlingen_ppo": "training_paper_astlingen_ppo",
    "astlingen_sac": "training_paper_astlingen_sac",
    "bellinge_ppo": "bellinge_ppo",
}


def resolve_training_trial(
    preset: str, workspace: Path, run_id: str, *, action_penalty: float | None,
) -> Path:
    """Find the completed trial by exact manifest identity, not by time or suffix."""
    experiment_id = training_experiment_id(preset)
    experiment_dir = workspace / "runs" / experiment_id
    matches = []
    for path in sorted(experiment_dir.glob("*/run_manifest.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest.get("experiment_id") == experiment_id and manifest.get("run_id") == run_id:
            matches.append((path.parent, manifest))
    if len(matches) != 1:
        raise ValueError(
            f"Expected one training trial with run ID {run_id!r} in {experiment_dir}; "
            f"found {len(matches)}. Use --training-run-id for a different run or --trial for an exact path."
        )
    trial, manifest = matches[0]
    expected_weight = load_preset(preset)["reward"]["action_delta_weight"] if action_penalty is None else action_penalty
    recorded_weight = manifest.get("metadata", {}).get("action_delta_penalty_weight")
    if recorded_weight != expected_weight:
        raise ValueError(
            f"Training run {run_id!r} recorded action penalty {recorded_weight!r}, not {expected_weight!r}. "
            "Use the matching --action-penalty or select another training run."
        )
    return trial


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preset", choices=PRESET_NAMES)
    parser.add_argument("--input", type=Path, required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--training-run-id", help="Training run ID (defaults to the preset's run ID from the guide).")
    source.add_argument("--trial", type=Path, help="Training trial directory; use its saved validation selection.")
    source.add_argument("--checkpoint", type=Path, help="Path to a specific trusted checkpoint.")
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--workspace", type=Path, default=Path("."), help="Parent directory for runs/ (default: current directory).")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--action-penalty", type=float, help="Match the trained sensitivity weight when evaluating a penalty model.")
    parser.add_argument("--validation-selected", action="store_true", help="Confirm checkpoint selection was completed without test-set results.")
    args = parser.parse_args()
    if args.split == "test" and not args.validation_selected:
        parser.error("Select the checkpoint using validation first, then pass --validation-selected.")
    workspace = args.workspace.resolve()
    checkpoint = args.checkpoint
    if checkpoint is None:
        try:
            trial = args.trial or resolve_training_trial(
                args.preset, workspace, args.training_run_id or DEFAULT_TRAINING_RUN_IDS[args.preset],
                action_penalty=args.action_penalty,
            )
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        path = trial / SELECTION_FILENAME
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            checkpoint = Path(record["checkpoint"])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(f"Could not read the checkpoint selection at {path}: {exc}")
    verify_assets(args.preset, args.input.resolve())
    print(execute(
        args.preset, input_path=args.input.resolve(), workspace=workspace,
        split=args.split, run_id=args.run_id, workers=args.workers,
        policy=CheckpointPolicy(checkpoint.resolve()), selected_on_validation=args.validation_selected,
        action_penalty=args.action_penalty,
    ))


if __name__ == "__main__":
    main()
