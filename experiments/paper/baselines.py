"""Run Astlingen uncontrolled/fixed/EFD or Bellinge native-rule baselines."""

import argparse
from pathlib import Path

from swmm_pilot.scenarios.astlingen import resolve_astlingen_runtime_input_with_controls

from .execution import execute
from .assets import verify_assets


def has_controls(path: Path) -> bool:
    """Reject accidentally stripped source models for fixed/native baselines."""
    in_controls = False
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line.startswith("["):
            in_controls = line.upper() == "[CONTROLS]"
        elif in_controls and line and not line.startswith(";"):
            return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=("astlingen", "bellinge"))
    parser.add_argument("mode", choices=("uncontrolled", "fixed", "efd", "native"))
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--efd-rules", type=Path)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--workspace", type=Path, default=Path("."), help="Parent directory for runs/ (default: current directory).")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if (args.scenario == "bellinge") != (args.mode == "native"):
        parser.error("Bellinge uses mode native; Astlingen uses uncontrolled, fixed, or efd.")
    input_path = args.input.resolve()
    verify_assets(f"{args.scenario}_ppo", input_path)
    workspace = args.workspace.resolve()
    if args.mode in {"fixed", "native"} and not has_controls(input_path):
        parser.error("The fixed/native baseline requires the original nonempty [CONTROLS] section.")
    if args.mode == "efd":
        rules = args.efd_rules or input_path.parent / "EFD_Control.txt"
        if not rules.is_file():
            parser.error(f"EFD rules not found: {rules}")
        input_path = resolve_astlingen_runtime_input_with_controls(
            shared_root=workspace, base_input_file=input_path,
            control_rules_file=rules, variant_name="paper_efd",
        )
    print(execute(
        f"{args.scenario}_ppo", input_path=input_path, workspace=workspace,
        split=args.split, run_id=args.run_id, workers=args.workers, policy="zero",
        native_controls=args.mode != "uncontrolled",
        control_mode=args.mode,
    ))


if __name__ == "__main__":
    main()
