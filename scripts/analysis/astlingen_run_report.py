"""Build one Astlingen run report under the run's report/ directory."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (REPO_ROOT, REPO_ROOT / "src"):
    _path_str = str(_path)
    if _path_str not in sys.path:
        sys.path.insert(0, _path_str)

from swmm_pilot.reporting import ReportBlockSpec, build_run_report, build_run_report_from_spec

SHARED_ROOT_ENV_VAR = "SWMM_PILOT_SHARED_ROOT"
SHARED_ROOT = Path(os.environ.get(SHARED_ROOT_ENV_VAR, str(REPO_ROOT))).resolve()
DEFAULT_BASELINE_RUNS_ROOTS = {
    "Uncontrolled": (SHARED_ROOT / "runs" / "baselines" / "Astlingen_PPO_Eval_Uncontrolled").resolve(),
    "EFD": (SHARED_ROOT / "runs" / "baselines" / "Astlingen_PPO_Eval_EFD").resolve(),
    "Fixed settings BC": (SHARED_ROOT / "runs" / "baselines" / "Astlingen_PPO_Eval_BC").resolve(),
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, default=None, help="Optional JSON report spec path.")
    parser.add_argument("--run-root", type=Path, default=None, help="RLlib trial or run root.")
    parser.add_argument(
        "--baseline-run",
        type=Path,
        default=None,
        help=(
            "Optional single comparison run root kept for backward compatibility. "
            "If omitted, the latest uncontrolled, EFD, and fixed-settings BC "
            "baselines are used when available."
        ),
    )
    parser.add_argument(
        "--comparison",
        action="append",
        default=None,
        help=(
            "Optional repeated comparison spec in the form "
            "'Label=/absolute/or/relative/run/root'."
        ),
    )
    parser.add_argument("--event-id", action="append", default=None, help="Optional event id for baseline comparisons.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Optional report output dir.")
    return parser.parse_args()


def _looks_like_run_dir(path: Path) -> bool:
    """Return whether a directory already looks like one concrete run folder."""
    if not path.is_dir():
        return False
    return any((path / name).exists() for name in ("result.json", "progress.csv", "params.json", "run_manifest.json"))


def _resolve_run_root(path: Path) -> Path:
    """Resolve one input path to a concrete run directory.

    Exact run folders are returned unchanged. Parent run roots resolve to the newest
    child directory that looks like a concrete run.
    """
    resolved = path.resolve()
    if _looks_like_run_dir(resolved):
        return resolved
    if not resolved.is_dir():
        raise FileNotFoundError(f"Run root does not exist: {resolved}")
    candidates = [
        child
        for child in resolved.iterdir()
        if child.is_dir()
        and not child.name.startswith(".")
        and _looks_like_run_dir(child)
    ]
    if not candidates:
        raise FileNotFoundError(
            f"No concrete run folders found under: {resolved}. "
            "Pass an exact run folder or a parent directory containing run folders."
        )
    candidates.sort(key=lambda item: item.stat().st_mtime, reverse=True)
    return candidates[0]


def _latest_run_root(runs_root: Path) -> Path | None:
    """Return the most recently modified run directory under one root."""
    if not runs_root.exists():
        return None
    candidates = [path for path in runs_root.iterdir() if path.is_dir()]
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime).resolve()


def _resolve_report_baseline_run(baseline_run: Path | None) -> Path | None:
    """Return the explicit or latest available fixed-settings Astlingen baseline run."""
    if baseline_run is not None:
        return baseline_run.resolve()
    return _latest_run_root(DEFAULT_BASELINE_RUNS_ROOTS["Fixed settings BC"])


def _parse_comparison_specs(values: list[str] | None) -> list[dict[str, Path | str]]:
    """Parse repeated CLI comparison specs."""
    specs: list[dict[str, Path | str]] = []
    for raw in values or ():
        label, separator, path_value = str(raw).partition("=")
        if not separator or not label.strip() or not path_value.strip():
            raise ValueError(
                "--comparison values must use the form "
                "'Label=/absolute/or/relative/run/root'."
            )
        specs.append({"label": label.strip(), "run": Path(path_value).resolve()})
    return specs


def _default_comparison_specs() -> list[dict[str, Path | str]]:
    """Return latest available built-in Astlingen comparison baselines."""
    specs: list[dict[str, Path | str]] = []
    for label, runs_root in DEFAULT_BASELINE_RUNS_ROOTS.items():
        run_root = _latest_run_root(runs_root)
        if run_root is not None:
            specs.append({"label": label, "run": run_root})
    return specs


def main() -> None:
    args = _parse_args()
    if args.spec is not None:
        print(build_run_report_from_spec(args.spec))
        return
    if args.run_root is None:
        raise ValueError("--run-root is required when --spec is not provided.")
    run_root = _resolve_run_root(args.run_root)
    baseline_run = _resolve_report_baseline_run(args.baseline_run)
    comparison_specs = _parse_comparison_specs(args.comparison) or _default_comparison_specs()
    if not comparison_specs and baseline_run is not None:
        comparison_specs = [{"label": "Fixed settings BC", "run": baseline_run}]
    blocks = [
        ReportBlockSpec("run_summary"),
        ReportBlockSpec("reward_summary"),
        ReportBlockSpec(
            "metric_trajectory",
            {
                "metric": "train/aggregate/cso_volume_sum",
                "section_title": "Training - CSO-Volume",
                "output_stem": "training_cso_volume",
                "plot_title": "Training - CSO-Volume",
                "x_label": "Training Iterations",
                "y_label": "CSO Volume [m3]",
            },
        ),
        ReportBlockSpec(
            "metric_trajectory",
            {
                "metric": "val/aggregate/cso_volume_sum",
                "section_title": "Validation - CSO-Volume",
                "output_stem": "validation_cso_volume",
                "plot_title": "Validation - CSO-Volume",
                "x_label": "Training Iterations",
                "y_label": "CSO Volume [m3]",
            },
        ),
    ]
    if comparison_specs:
        blocks.append(
            ReportBlockSpec(
                "eval_event_overview",
                {
                    "section_title": "Eval Event Comparisons",
                    "plot_title": "Event Comparison Combined Sewer Overflow",
                    "value_label": "CSO Volume [m3]",
                    "comparison_runs": comparison_specs,
                },
            )
        )
        if args.event_id:
            for event_id in tuple(args.event_id):
                blocks.append(
                    ReportBlockSpec(
                        "event_comparison",
                        {
                            "event_id": event_id,
                            "comparison_runs": comparison_specs,
                        },
                    )
                )
        else:
            blocks.append(
                ReportBlockSpec(
                    "eval_event_comparisons",
                    {"comparison_runs": comparison_specs},
                )
            )
    else:
        blocks.append(
            ReportBlockSpec(
                "eval_event_overview",
                {
                    "section_title": "Eval Event Overview",
                    "plot_title": "Event Comparison Combined Sewer Overflow",
                    "value_label": "CSO Volume [m3]",
                },
            )
        )
    report_path = build_run_report(
        run_root,
        output_dir=args.output_dir,
        blocks=blocks,
        baseline_run=Path(comparison_specs[0]["run"]).resolve() if comparison_specs else baseline_run,
        baseline_label=str(comparison_specs[0]["label"]) if comparison_specs else "Baseline control",
    )
    print(report_path)


if __name__ == "__main__":
    main()
