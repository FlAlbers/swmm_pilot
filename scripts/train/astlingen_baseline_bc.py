"""Run Astlingen baseline-control sweeps and store artifacts under runs/baselines."""

from __future__ import annotations

import argparse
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
from swmm_pilot.scenario_tools import CatalogEventSelection, prepare_catalog_events
from swmm_pilot.scenarios.astlingen import (
    ASTLINGEN_EVENT_CATALOG_RELATIVE_PATH,
    ensure_astlingen_input_file,
)


SHARED_ROOT_ENV_VAR = "SWMM_PILOT_SHARED_ROOT"
SHARED_ROOT = Path(os.environ.get(SHARED_ROOT_ENV_VAR, str(REPO_ROOT))).resolve()
DEFAULT_OUTPUT_ROOT = (SHARED_ROOT / "runs/baselines/Astlingen_BC").resolve()
DEFAULT_NUM_WORKERS = max(1, min(4, (os.cpu_count() or 1)))
EVENT_CATALOG_SELECTION = CatalogEventSelection(
    catalog_path=ASTLINGEN_EVENT_CATALOG_RELATIVE_PATH,
    years=(2000,),
    months=None,
    min_avg_depth_mm=None,
    max_avg_depth_mm=None,
    min_peak_intensity_mm_per_hour=None,
    max_peak_intensity_mm_per_hour=None,
    sample_count=None,
    validation_split_fraction=1.0 / 6.0,
    event_split_seed=42,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-id",
        default=None,
        help="Optional run id. Defaults to bc_<timestamp>.",
    )
    parser.add_argument(
        "--base-input-file",
        type=Path,
        default=None,
        help="Baseline SWMM INP used as the source model for every event window.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Output root for baseline runs.",
    )
    parser.add_argument(
        "--control-interval-sec",
        type=int,
        default=60,
        help="SWMM control/logging step size in seconds.",
    )
    parser.add_argument(
        "--include-train-events",
        action="store_true",
        help="Include Astlingen training events in the baseline sweep.",
    )
    parser.add_argument(
        "--include-eval-events",
        action="store_true",
        help="Include Astlingen evaluation events in the baseline sweep.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=DEFAULT_NUM_WORKERS,
        help="Number of direct-executor workers.",
    )
    return parser.parse_args()


def _resolve_input_path(path: Path | None) -> Path:
    if path is None:
        return ensure_astlingen_input_file(shared_root=SHARED_ROOT)
    if path.exists():
        return path.resolve()
    raise FileNotFoundError(f"Baseline input does not exist: {path}")


def _build_event_specs(
    *,
    shared_root: Path,
    base_input_file: Path,
    include_train_events: bool,
    include_eval_events: bool,
) -> list[EventSpec]:
    include_train = include_train_events or not include_eval_events
    include_eval = include_eval_events or not include_train_events
    train_events, eval_events, _metadata = prepare_catalog_events(
        shared_root=shared_root,
        selection=CatalogEventSelection(
            **{
                **EVENT_CATALOG_SELECTION.__dict__,
                "catalog_path": (shared_root / EVENT_CATALOG_SELECTION.catalog_path).resolve(),
            }
        ),
        base_input_file=base_input_file,
        default_catalog_path=ASTLINGEN_EVENT_CATALOG_RELATIVE_PATH,
    )
    event_specs: list[EventSpec] = []
    if include_train:
        event_specs.extend(train_events)
    if include_eval:
        event_specs.extend(eval_events)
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
    base_input_file = _resolve_input_path(args.base_input_file)
    event_specs = _build_event_specs(
        shared_root=SHARED_ROOT,
        base_input_file=base_input_file,
        include_train_events=bool(args.include_train_events),
        include_eval_events=bool(args.include_eval_events),
    )
    run_id = args.run_id or f"bc_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_spec = RunSpec(
        experiment_id="Astlingen_BC",
        events=event_specs,
        env_config=_build_baseline_env_config(int(args.control_interval_sec)),
        backend="direct_executor",
        backend_config={
            "output_root": str(Path(args.output_root).resolve()),
            "policy": "zero",
            "num_workers": int(args.num_workers),
            "write_episode_logs": True,
            "write_env_artifacts": True,
        },
        metadata={
            "baseline_input_file": str(base_input_file),
            "baseline_mode": "run SWMM baseline controls with no RL actions",
            "control_interval_sec": int(args.control_interval_sec),
        },
    )
    orchestrator = RunOrchestrator()
    result = orchestrator.run(
        run_spec,
        SchedulerContext.local_default(),
        run_id=run_id,
    )
    run_root = Path(args.output_root).resolve() / run_id
    write_run_manifest(
        run_root,
        algorithm="Baseline control",
        run_type="direct_executor",
        experiment_id="Astlingen_BC",
        run_id=run_id,
        framework=None,
        training={
            "num_workers": int(args.num_workers),
            "event_count": len(event_specs),
        },
        env_config=_build_baseline_env_config(int(args.control_interval_sec)),
        metadata={
            "baseline_input_file": str(base_input_file),
            "event_catalog_path": str((SHARED_ROOT / EVENT_CATALOG_SELECTION.catalog_path).resolve()),
            "event_years": list(EVENT_CATALOG_SELECTION.years or ()),
            "event_months": list(EVENT_CATALOG_SELECTION.months or ()),
            "min_avg_depth_mm": EVENT_CATALOG_SELECTION.min_avg_depth_mm,
            "max_avg_depth_mm": EVENT_CATALOG_SELECTION.max_avg_depth_mm,
            "min_peak_intensity_mm_per_hour": EVENT_CATALOG_SELECTION.min_peak_intensity_mm_per_hour,
            "max_peak_intensity_mm_per_hour": EVENT_CATALOG_SELECTION.max_peak_intensity_mm_per_hour,
            "sample_count": EVENT_CATALOG_SELECTION.sample_count,
            "validation_split_fraction": EVENT_CATALOG_SELECTION.validation_split_fraction,
            "event_split_seed": EVENT_CATALOG_SELECTION.event_split_seed,
            "simulation_lead_hours": EVENT_CATALOG_SELECTION.simulation_lead_hours,
            "simulation_tail_hours": EVENT_CATALOG_SELECTION.simulation_tail_hours,
        },
    )
    print_result(
        "astlingen_baseline_bc",
        run_id=result.run_id,
        experiment_id=result.experiment_id,
        output_root=str(Path(args.output_root).resolve()),
        run_root=str(run_root),
        event_count=len(event_specs),
    )


if __name__ == "__main__":
    main()
