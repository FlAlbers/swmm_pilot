"""Exploratory diagnostics helpers for SWMM-Pilot run artifacts."""

from swmm_pilot.diagnostics.datasets import (
    EpisodeStepSeries,
    RunDataset,
    load_episode_steps,
    load_run_dataset,
    load_run_datasets,
    summarize_datasets,
    write_summary_table,
)
from swmm_pilot.diagnostics.plots import (
    plot_episode_metric,
    plot_metric_by_episode,
    plot_metric_bars,
    plot_metric_violins,
    write_diagnostic_plots,
)

__all__ = [
    "EpisodeStepSeries",
    "RunDataset",
    "load_episode_steps",
    "load_run_dataset",
    "load_run_datasets",
    "summarize_datasets",
    "write_summary_table",
    "plot_episode_metric",
    "plot_metric_by_episode",
    "plot_metric_bars",
    "plot_metric_violins",
    "write_diagnostic_plots",
]
