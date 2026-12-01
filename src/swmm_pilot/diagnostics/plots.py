"""Matplotlib diagnostics for episode summaries and step-level run artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from swmm_pilot.diagnostics.datasets import RunDataset, load_episode_steps, write_summary_table


def plot_metric_bars(
    datasets: Sequence[RunDataset],
    metric: str = "episode_reward",
    *,
    output_path: str | Path | None = None,
    title: str | None = None,
):
    """Plot per-dataset mean bars for one summary metric."""
    plt = _import_pyplot()
    labels: list[str] = []
    means: list[float] = []
    counts: list[int] = []
    for dataset in datasets:
        values = dataset.numeric_values(metric)
        if not values:
            continue
        labels.append(dataset.label)
        means.append(sum(values) / len(values))
        counts.append(len(values))
    if not labels:
        raise ValueError(f"No numeric values found for metric {metric!r}")

    fig, ax = plt.subplots(figsize=_figure_size(labels))
    bars = ax.bar(labels, means, color="#3b82f6")
    ax.set_ylabel(metric)
    ax.set_title(title or f"{metric} mean by dataset")
    ax.grid(axis="y", color="#d9d9d9", linewidth=0.7)
    ax.set_axisbelow(True)
    for bar, mean, count in zip(bars, means, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{mean:.3g}\nn={count}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    fig.tight_layout()
    return _save_or_return(fig, output_path)


def plot_metric_violins(
    datasets: Sequence[RunDataset],
    metric: str = "episode_reward",
    *,
    output_path: str | Path | None = None,
    title: str | None = None,
):
    """Plot per-dataset metric distributions as violin plots."""
    plt = _import_pyplot()
    labels: list[str] = []
    values_by_dataset: list[list[float]] = []
    for dataset in datasets:
        values = dataset.numeric_values(metric)
        if values:
            labels.append(dataset.label)
            values_by_dataset.append(values)
    if not values_by_dataset:
        raise ValueError(f"No numeric values found for metric {metric!r}")

    fig, ax = plt.subplots(figsize=_figure_size(labels))
    parts = ax.violinplot(values_by_dataset, showmeans=True, showextrema=True)
    for body in parts["bodies"]:
        body.set_facecolor("#14b8a6")
        body.set_edgecolor("#0f766e")
        body.set_alpha(0.65)
    ax.set_xticks(range(1, len(labels) + 1), labels)
    ax.set_ylabel(metric)
    ax.set_title(title or f"{metric} distribution by dataset")
    ax.grid(axis="y", color="#d9d9d9", linewidth=0.7)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return _save_or_return(fig, output_path)


def plot_metric_by_episode(
    datasets: Sequence[RunDataset],
    metric: str = "episode_reward",
    *,
    output_path: str | Path | None = None,
    title: str | None = None,
):
    """Plot one summary metric across episode order for each dataset."""
    plt = _import_pyplot()
    series: list[tuple[str, list[float]]] = []
    for dataset in datasets:
        values = dataset.numeric_values(metric)
        if values:
            series.append((dataset.label, values))
    if not series:
        raise ValueError(f"No numeric values found for metric {metric!r}")

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    for label, values in series:
        ax.plot(range(1, len(values) + 1), values, marker="o", markersize=3.5, linewidth=1.3, label=label)
    ax.set_xlabel("episode")
    ax.set_ylabel(metric)
    ax.set_title(title or f"{metric} by episode")
    ax.grid(color="#d9d9d9", linewidth=0.7)
    ax.legend()
    fig.tight_layout()
    return _save_or_return(fig, output_path)


def plot_episode_metric(
    datasets: Sequence[RunDataset],
    event_id: str,
    metric: str = "reward",
    *,
    output_path: str | Path | None = None,
    title: str | None = None,
):
    """Plot one step-level metric over time for a shared event or episode id."""
    plt = _import_pyplot()
    series = []
    for dataset in datasets:
        try:
            step_series = load_episode_steps(dataset, event_id)
        except FileNotFoundError:
            continue
        values = step_series.numeric_values(metric)
        if values:
            series.append((dataset.label, values))
    if not series:
        raise ValueError(f"No numeric step values found for metric {metric!r} and event {event_id!r}")

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    for label, values in series:
        ax.plot(range(len(values)), values, label=label, linewidth=1.4)
    ax.set_xlabel("step")
    ax.set_ylabel(metric)
    ax.set_title(title or f"{metric} over event {event_id}")
    ax.grid(color="#d9d9d9", linewidth=0.7)
    ax.legend()
    fig.tight_layout()
    return _save_or_return(fig, output_path)


def write_diagnostic_plots(
    datasets: Sequence[RunDataset],
    output_dir: str | Path,
    *,
    metrics: Sequence[str] = ("episode_reward", "episode_steps"),
    event_ids: Sequence[str] = (),
    step_metrics: Sequence[str] = ("reward",),
) -> list[Path]:
    """Write run-level, episode-level, and optional event-level diagnostics."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for metric in metrics:
        bar_path = output / f"{_slug(metric)}_bars.png"
        violin_path = output / f"{_slug(metric)}_violins.png"
        episode_path = output / f"{_slug(metric)}_by_episode.png"
        plot_metric_bars(datasets, metric, output_path=bar_path)
        plot_metric_violins(datasets, metric, output_path=violin_path)
        plot_metric_by_episode(datasets, metric, output_path=episode_path)
        written.extend([bar_path, violin_path, episode_path])
    summary_path = output / "metric_summary.csv"
    write_summary_table(datasets, summary_path, metrics)
    written.append(summary_path)
    for event_id in event_ids:
        for metric in step_metrics:
            path = output / f"{_slug(event_id)}_{_slug(metric)}_episode.png"
            plot_episode_metric(datasets, event_id, metric, output_path=path)
            written.append(path)
    return written


def _import_pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "Analysis plotting requires matplotlib. Install matplotlib directly "
            'or use an extra that includes it, such as `".[training]"` or `".[notebooks]"`.'
        ) from exc
    return plt


def _figure_size(labels: Sequence[str]) -> tuple[float, float]:
    width = max(6.0, min(14.0, 1.6 * len(labels) + 3.0))
    return width, 4.8


def _save_or_return(fig, output_path: str | Path | None):
    if output_path is None:
        return fig
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    fig.clf()
    return path


def _slug(value: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in value).strip("_").lower()
