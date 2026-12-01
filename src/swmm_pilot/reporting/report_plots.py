"""Reusable plotting helpers for report blocks."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from .report_loaders import parse_time_or_none
from .report_models import CheckpointMetricRecord, EventSeriesArtifact


SERIES_COLORS = (
    "#d62728",
    "#0072b2",
    "#009e73",
    "#e69f00",
    "#cc79a7",
    "#56b4e9",
    "#d55e00",
)


def plot_checkpoint_metric_trajectory(
    records: Sequence[CheckpointMetricRecord],
    *,
    output_path: Path,
    metric_label: str,
    title: str | None = None,
    x_label: str = "training iteration",
    y_label: str | None = None,
    font_scale: float = 1.0,
    figure_scale: float = 1.0,
) -> Path:
    """Plot one metric over training iteration."""
    plt = _import_pyplot()
    fig, ax = plt.subplots(figsize=_scaled_figsize((9.5, 4.8), figure_scale))
    ordered = sorted(records, key=lambda row: int(row.training_iteration))
    iterations = [row.training_iteration for row in ordered]
    values = [row.metric_value for row in ordered]
    ax.plot(iterations, values, marker="o", linewidth=1.5, markersize=3.5, color=SERIES_COLORS[0])
    ax.set_xlabel(x_label, fontsize=_scaled(10, font_scale))
    ax.set_ylabel(y_label or metric_label, fontsize=_scaled(10, font_scale))
    ax.set_title(title or f"{metric_label} by checkpoint", fontsize=_scaled(12, font_scale))
    ax.tick_params(axis="both", labelsize=_scaled(10, font_scale))
    ax.grid(color="#d9d9d9", linewidth=0.7)
    fig.tight_layout()
    return _save_figure(fig, output_path)


def plot_checkpoint_ranking(
    records: Sequence[CheckpointMetricRecord],
    *,
    output_path: Path,
    metric_label: str,
    font_scale: float = 1.0,
    figure_scale: float = 1.0,
) -> Path:
    """Plot the top checkpoint values as a horizontal ranking chart."""
    plt = _import_pyplot()
    fig, ax = plt.subplots(figsize=_scaled_figsize((9.5, 5.4), figure_scale))
    top_records = list(records[: min(10, len(records))])
    labels = [f"iter {item.training_iteration}" for item in top_records]
    values = [item.metric_value for item in top_records]
    bars = ax.barh(labels, values, color=SERIES_COLORS[0])
    ax.invert_yaxis()
    ax.set_xlabel(metric_label, fontsize=_scaled(10, font_scale))
    ax.set_title(f"Best checkpoints by {metric_label}", fontsize=_scaled(12, font_scale))
    ax.tick_params(axis="both", labelsize=_scaled(10, font_scale))
    ax.grid(axis="x", color="#d9d9d9", linewidth=0.7)
    ax.set_axisbelow(True)
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_width(),
            bar.get_y() + bar.get_height() / 2,
            f" {value:.2f}",
            va="center",
            ha="left",
            fontsize=_scaled(9, font_scale),
        )
    fig.tight_layout()
    return _save_figure(fig, output_path)


def plot_event_series_comparison(
    artifacts: Sequence[EventSeriesArtifact],
    *,
    output_path: Path,
    title: str,
    value_label: str,
    font_scale: float = 1.0,
    figure_scale: float = 1.0,
) -> Path:
    """Plot one shared value column over event time for multiple datasets."""
    plt = _import_pyplot()
    fig, ax = plt.subplots(figsize=_scaled_figsize((10.5, 5.2), figure_scale))
    for index, artifact in enumerate(artifacts):
        color = _series_color_for_label(artifact.label, index=index)
        times = [parse_time_or_none(str(row.get(artifact.time_column, ""))) for row in artifact.rows]
        values = [float(row[artifact.value_column]) for row in artifact.rows]
        if all(time_value is not None for time_value in times):
            ax.plot(times, values, linewidth=1.8, label=artifact.label, color=color)
            ax.set_xlabel("time", fontsize=_scaled(10, font_scale))
        else:
            ax.plot(range(len(values)), values, linewidth=1.8, label=artifact.label, color=color)
            ax.set_xlabel("step", fontsize=_scaled(10, font_scale))
    ax.set_ylabel(value_label, fontsize=_scaled(10, font_scale))
    ax.set_title(title, fontsize=_scaled(12, font_scale))
    ax.tick_params(axis="both", labelsize=_scaled(10, font_scale))
    ax.grid(color="#d9d9d9", linewidth=0.7)
    ax.legend(fontsize=_scaled(10, font_scale))
    fig.tight_layout()
    return _save_figure(fig, output_path)


def plot_event_final_value_bars(
    artifacts: Sequence[EventSeriesArtifact],
    *,
    output_path: Path,
    title: str,
    value_label: str,
    font_scale: float = 1.0,
    figure_scale: float = 1.0,
) -> Path:
    """Plot the final event values as a grouped bar chart."""
    plt = _import_pyplot()
    fig, ax = plt.subplots(figsize=_scaled_figsize((7.5, 4.8), figure_scale))
    labels = [artifact.label for artifact in artifacts]
    values = [artifact.final_value for artifact in artifacts]
    colors = [_series_color_for_label(label, index=index) for index, label in enumerate(labels)]
    bars = ax.bar(labels, values, color=colors)
    ax.set_ylabel(value_label, fontsize=_scaled(10, font_scale))
    ax.set_title(title, fontsize=_scaled(12, font_scale))
    ax.tick_params(axis="both", labelsize=_scaled(10, font_scale))
    ax.grid(axis="y", color="#d9d9d9", linewidth=0.7)
    ax.set_axisbelow(True)
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=_scaled(9, font_scale),
        )
    fig.tight_layout()
    return _save_figure(fig, output_path)


def _import_pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "Report plotting requires matplotlib. Install matplotlib directly "
            'or use an extra that includes it, such as `".[training]"` or `".[notebooks]"`.'
        ) from exc
    return plt


def _save_figure(fig, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt = _import_pyplot()
    plt.close(fig)
    return output_path


def _series_color_for_label(label: str, *, index: int) -> str:
    normalized = str(label).strip().lower()
    if "baseline" in normalized:
        return "#000000"
    if index == 0:
        return SERIES_COLORS[0]
    return SERIES_COLORS[1 + ((index - 1) % (len(SERIES_COLORS) - 1))]


def _scaled(base_size: int | float, font_scale: float) -> float:
    return float(base_size) * max(float(font_scale), 0.1)


def _scaled_figsize(base_size: tuple[float, float], figure_scale: float) -> tuple[float, float]:
    scale = max(float(figure_scale), 0.1)
    return (base_size[0] * scale, base_size[1] * scale)
