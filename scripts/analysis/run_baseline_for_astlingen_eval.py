"""Simulate baseline control for the eval events of one Astlingen PPO run."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (REPO_ROOT, REPO_ROOT / "src"):
    _path_str = str(_path)
    if _path_str not in sys.path:
        sys.path.insert(0, _path_str)

from scripts.smoke_tests._shared import print_result
from swmm_pilot.reporting import write_run_manifest
from swmm_pilot.orchestration import EventSpec, RunOrchestrator, RunSpec, SchedulerContext
from swmm_pilot.scenarios.astlingen import (
    ensure_astlingen_input_file,
    resolve_astlingen_runtime_input,
    resolve_astlingen_runtime_input_with_controls,
)
from swmm_pilot.scenarios.astlingen_assets import ensure_astlingen_assets


SHARED_ROOT_ENV_VAR = "SWMM_PILOT_SHARED_ROOT"
SHARED_ROOT = Path(os.environ.get(SHARED_ROOT_ENV_VAR, str(REPO_ROOT))).resolve()
DEFAULT_PPO_RUNS_ROOT = (SHARED_ROOT / "runs" / "ray_results" / "Astlingen_PPO").resolve()
DEFAULT_OUTPUT_ROOTS = {
    "uncontrolled": (SHARED_ROOT / "runs" / "baselines" / "Astlingen_PPO_Eval_Uncontrolled").resolve(),
    "bc": (SHARED_ROOT / "runs" / "baselines" / "Astlingen_PPO_Eval_BC").resolve(),
    "efd": (SHARED_ROOT / "runs" / "baselines" / "Astlingen_PPO_Eval_EFD").resolve(),
}
BASELINE_EXPERIMENT_IDS = {
    "uncontrolled": "Astlingen_PPO_Eval_Uncontrolled",
    "bc": "Astlingen_PPO_Eval_BC",
    "efd": "Astlingen_PPO_Eval_EFD",
}
BASELINE_LABELS = {
    "uncontrolled": "uncontrolled",
    "bc": "fixed_settings_bc",
    "efd": "equal_filling_degree",
}
DEFAULT_NUM_WORKERS = max(1, min(4, (os.cpu_count() or 1)))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ppo-runs-root",
        type=Path,
        default=DEFAULT_PPO_RUNS_ROOT,
        help="Root directory containing Astlingen PPO trial folders.",
    )
    parser.add_argument(
        "--run-root",
        type=Path,
        default=None,
        help="Explicit Astlingen PPO run root. If omitted, the latest run is used.",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Optional baseline run id. Defaults to <control-mode>_eval_<timestamp>.",
    )
    parser.add_argument(
        "--control-mode",
        choices=("uncontrolled", "bc", "efd"),
        default="bc",
        help=(
            "Baseline control mode. 'uncontrolled' strips embedded controls, "
            "'bc' uses the Astlingen model's embedded base-case rules, and "
            "'efd' rewrites the controls section with EFD_Control.txt."
        ),
    )
    parser.add_argument(
        "--base-input-file",
        type=Path,
        default=None,
        help="Baseline SWMM INP used as the source model for every eval event window.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Output root for the generated baseline run. Defaults depend on --control-mode.",
    )
    parser.add_argument(
        "--control-interval-sec",
        type=int,
        default=None,
        help="Override baseline control interval. Defaults to the PPO run control interval.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=DEFAULT_NUM_WORKERS,
        help="Number of direct-executor workers.",
    )
    return parser.parse_args()


def _latest_run_root(runs_root: Path) -> Path:
    candidates = [path for path in runs_root.iterdir() if path.is_dir() and path.name.startswith("ppo_")]
    if not candidates:
        raise FileNotFoundError(f"No Astlingen PPO run directories found under {runs_root}")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _resolve_input_path(path: Path | None) -> Path:
    if path is None:
        return ensure_astlingen_input_file(shared_root=SHARED_ROOT)
    if path.exists():
        return path.resolve()
    raise FileNotFoundError(f"Baseline input does not exist: {path}")


def _resolve_baseline_input_path(
    *,
    control_mode: str,
    base_input_file: Path | None,
) -> Path:
    """Return the concrete SWMM input for one requested baseline control mode."""
    source_input = _resolve_input_path(base_input_file)
    if control_mode == "uncontrolled":
        return resolve_astlingen_runtime_input(
            shared_root=SHARED_ROOT,
            base_input_file=source_input,
            strip_model_controls=True,
        )
    if control_mode == "bc":
        return source_input
    if control_mode == "efd":
        assets = ensure_astlingen_assets(target_dir=source_input.parent)
        return resolve_astlingen_runtime_input_with_controls(
            shared_root=SHARED_ROOT,
            control_rules_file=assets.control_rules_file,
            base_input_file=source_input,
            variant_name="efd_control",
        )
    raise ValueError(f"Unsupported control mode: {control_mode!r}")


def _resolve_output_root(
    output_root: Path | None,
    *,
    control_mode: str,
) -> Path:
    """Return the requested or mode-specific default baseline output root."""
    if output_root is not None:
        return output_root.resolve()
    return DEFAULT_OUTPUT_ROOTS[control_mode].resolve()


def _load_control_interval_sec(run_root: Path) -> int:
    manifest_path = run_root / "run_manifest.json"
    if not manifest_path.exists():
        return 300
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    env_config = dict(payload.get("env_config") or {})
    if env_config.get("control_interval_sec") is not None:
        return int(env_config["control_interval_sec"])
    metadata = dict(payload.get("metadata") or {})
    if metadata.get("control_interval_sec") is not None:
        return int(metadata["control_interval_sec"])
    return 300


def _load_eval_event_specs(run_root: Path, *, base_input_file: Path) -> list[EventSpec]:
    eval_events_path = run_root / "scenario" / "eval_events.json"
    if not eval_events_path.exists():
        raise FileNotFoundError(f"Eval event manifest not found: {eval_events_path}")
    payload = json.loads(eval_events_path.read_text(encoding="utf-8"))
    event_specs: list[EventSpec] = []
    for row in payload.get("events", ()):
        event_specs.append(
            EventSpec(
                event_id=str(row["event_id"]),
                base_input_file=base_input_file,
                overrides=dict(row.get("input_overrides") or {}),
                metadata=dict(row.get("metadata") or {}),
            )
        )
    if not event_specs:
        raise ValueError(f"No eval events found in {eval_events_path}")
    return event_specs


def _build_baseline_env_config(control_interval_sec: int) -> dict[str, object]:
    return {
        "observation_spec": ["system.rainfall"],
        "log_spec": [
            "link.V2.current_setting",
            "link.V2.flow",
            "link.V3.current_setting",
            "link.V3.flow",
            "link.V4.current_setting",
            "link.V4.flow",
            "link.V6.current_setting",
            "link.V6.flow",
            "system.flood_vol_total",
            "system.flood_vol_delta",
            "system.rainfall",
        ],
        "control_specs": [],
        "control_interval_sec": int(control_interval_sec),
        "episode_artifact_mode": "full",
        "full_artifacts_every_n_episodes": None,
        "auto_configure_swmm_reporting": True,
    }


def main() -> None:
    args = _parse_args()
    run_root = args.run_root.resolve() if args.run_root is not None else _latest_run_root(args.ppo_runs_root.resolve())
    output_root = _resolve_output_root(args.output_root, control_mode=args.control_mode)
    base_input_file = _resolve_baseline_input_path(
        control_mode=args.control_mode,
        base_input_file=args.base_input_file,
    )
    control_interval_sec = int(args.control_interval_sec or _load_control_interval_sec(run_root))
    event_specs = _load_eval_event_specs(run_root, base_input_file=base_input_file)
    run_id = args.run_id or f"{args.control_mode}_eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    experiment_id = BASELINE_EXPERIMENT_IDS[args.control_mode]
    baseline_label = BASELINE_LABELS[args.control_mode]

    run_spec = RunSpec(
        experiment_id=experiment_id,
        events=event_specs,
        env_config=_build_baseline_env_config(control_interval_sec),
        backend="direct_executor",
        backend_config={
            "output_root": str(output_root),
            "policy": "zero",
            "num_workers": int(args.num_workers),
            "write_episode_logs": True,
            "write_env_artifacts": True,
        },
        metadata={
            "baseline_input_file": str(base_input_file),
            "baseline_mode": (
                "run Astlingen with embedded SWMM controls stripped and no RL actions"
                if args.control_mode == "uncontrolled"
                else (
                    "run Astlingen base-case fixed-settings controls for PPO eval events with no RL actions"
                    if args.control_mode == "bc"
                    else "run Astlingen equal-filling-degree controls for PPO eval events with no RL actions"
                )
            ),
            "baseline_control_mode": args.control_mode,
            "baseline_label": baseline_label,
            "control_interval_sec": control_interval_sec,
            "source_ppo_run_root": str(run_root),
            "source_eval_manifest": str((run_root / "scenario" / "eval_events.json").resolve()),
        },
    )
    orchestrator = RunOrchestrator()
    result = orchestrator.run(
        run_spec,
        SchedulerContext.local_default(),
        run_id=run_id,
    )
    baseline_run_root = output_root / run_id
    write_run_manifest(
        baseline_run_root,
        algorithm="Baseline control",
        run_type="direct_executor",
        experiment_id=experiment_id,
        run_id=run_id,
        framework=None,
        training={
            "num_workers": int(args.num_workers),
            "event_count": len(event_specs),
        },
        env_config=_build_baseline_env_config(control_interval_sec),
        metadata={
            "baseline_input_file": str(base_input_file),
            "baseline_control_mode": args.control_mode,
            "baseline_label": baseline_label,
            "source_ppo_run_root": str(run_root),
            "source_eval_manifest": str((run_root / "scenario" / "eval_events.json").resolve()),
            "eval_event_ids": [event.event_id for event in event_specs],
            "control_interval_sec": control_interval_sec,
        },
    )
    print_result(
        f"astlingen_eval_baseline_{args.control_mode}",
        run_id=result.run_id,
        experiment_id=result.experiment_id,
        output_root=str(output_root),
        run_root=str(baseline_run_root),
        event_count=len(event_specs),
        source_ppo_run_root=str(run_root),
        control_mode=args.control_mode,
    )


if __name__ == "__main__":
    main()
