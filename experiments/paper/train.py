"""Train a final manuscript preset from the frozen event assignments."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess

from .configuration import PAPER_ROOT, PRESET_NAMES, build_training_spec, load_preset
from .assets import sha256, verify_assets
from .select_checkpoint import select_checkpoint


def runtime_provenance(name: str, input_path: Path) -> dict:
    """Record this execution, without pretending to recover historical versions."""
    repo = PAPER_ROOT.parents[1]
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=False)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True, check=False)
    packages = {}
    for package in ("swmm_pilot", "ray", "torch", "gymnasium", "numpy", "pandas", "pyswmm", "swmm-toolkit", "swmm-api", "mlflow"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    scenario = load_preset(name)["scenario"]
    return {
        "paper_preset": name,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": commit.stdout.strip() if commit.returncode == 0 else None,
        "working_tree_status": status.stdout.splitlines() if status.returncode == 0 else None,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages,
        "input_sha256": sha256(input_path),
        "preset_sha256": sha256(PAPER_ROOT / "reference/presets.json"),
        "events_sha256": sha256(PAPER_ROOT / "reference" / f"{scenario}_events.json"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preset", choices=PRESET_NAMES)
    parser.add_argument("--input", type=Path, required=True, help="Original SWMM model with its source controls and rainfall files.")
    parser.add_argument("--workspace", type=Path, default=Path("."), help="Parent directory for runs/ (default: current directory).")
    parser.add_argument("--tracking-uri")
    parser.add_argument("--run-id")
    parser.add_argument("--action-penalty", type=float, help="Sensitivity weight; defaults to the primary preset.")
    parser.add_argument("--dry-run", action="store_true", help="Compile and preview the setup without launching Ray or SWMM.")
    args = parser.parse_args()
    input_path = args.input.resolve()
    if not input_path.is_file():
        parser.error(f"SWMM input not found: {input_path}")
    verify_assets(args.preset, input_path)
    workspace = args.workspace.resolve()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_id = args.run_id or f"{args.preset}_{timestamp}"
    spec = build_training_spec(
        args.preset, input_path=input_path, workspace=workspace, run_id=run_id,
        tracking_uri=args.tracking_uri, action_penalty=args.action_penalty,
    )
    provenance_dir = spec.run.resolved_output_root / "provenance"
    provenance_dir.mkdir(parents=True, exist_ok=True)
    provenance_path = provenance_dir / f"{run_id}.json"
    if provenance_path.exists():
        parser.error(f"Run identity already recorded: {provenance_path}; choose a new --run-id.")
    provenance = runtime_provenance(args.preset, input_path)
    provenance.update(dry_run=args.dry_run, action_penalty=args.action_penalty)
    provenance_path.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    if args.dry_run:
        from swmm_pilot.training import print_training_preview

        print_training_preview(spec, label=args.preset, extra={
            "training_events": len(spec.scenario.train_events),
            "validation_events": len(spec.scenario.eval_events),
        })
        print(provenance_path)
        return
    from swmm_pilot.training.runtime import resolve_trial_root, run_training_entrypoint

    _, results = run_training_entrypoint(spec, preview_label=args.preset)
    trial = resolve_trial_root(results)
    if trial is None:
        parser.exit(1, "Training returned no trial directory for checkpoint selection.\n")
    print(f"Trial directory: {trial}")
    try:
        selection = select_checkpoint(trial)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Training outputs were saved, but checkpoint selection failed: {exc}\n")
    print(f"Selected validation iteration {selection['iteration']}: {selection['checkpoint']}")


if __name__ == "__main__":
    main()
