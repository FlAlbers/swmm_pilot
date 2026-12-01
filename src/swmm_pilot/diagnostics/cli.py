"""CLI for generating run diagnostics plots."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from swmm_pilot.diagnostics.datasets import load_run_datasets
from swmm_pilot.diagnostics.plots import write_diagnostic_plots


def build_parser() -> argparse.ArgumentParser:
    """Build the diagnostics CLI parser."""
    parser = argparse.ArgumentParser(
        prog="python -m swmm_pilot.diagnostics",
        description="Create diagnostics plots from SWMM-Pilot run artifacts.",
    )
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        help="Run directory or episode summary CSV. Repeat for comparisons.",
    )
    parser.add_argument(
        "--label",
        action="append",
        help="Display label for a run. Repeat in the same order as --run.",
    )
    parser.add_argument(
        "--out-dir",
        default="diagnostics",
        help="Directory for generated PNG files.",
    )
    parser.add_argument(
        "--metric",
        action="append",
        default=None,
        help="Episode summary metric for bars and violins. Repeat as needed.",
    )
    parser.add_argument(
        "--event-id",
        action="append",
        default=None,
        help="Optional event or episode id for step-level drill-down plots. Repeat as needed.",
    )
    parser.add_argument(
        "--step-metric",
        action="append",
        default=None,
        help="Step-level metric for event plots. Repeat as needed.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the diagnostics CLI."""
    args = build_parser().parse_args(argv)
    labels = args.label
    datasets = load_run_datasets(args.run, labels=labels)
    written = write_diagnostic_plots(
        datasets,
        Path(args.out_dir),
        metrics=tuple(args.metric or ("episode_reward", "episode_steps")),
        event_ids=tuple(args.event_id or ()),
        step_metrics=tuple(args.step_metric or ("reward",)),
    )
    for path in written:
        print(path)
    return 0
