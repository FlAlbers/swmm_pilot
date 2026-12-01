"""Typed report contracts for run-level report generation."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class ReportBlockSpec:
    """Declarative definition of one report block."""

    block_type: str
    params: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ReportPlotStyle:
    """Small style override payload for plot rendering."""

    font_scale: float = 1.0
    figure_scale: float = 1.0


@dataclass
class ReportContext:
    """Mutable context shared across report blocks."""

    run_root: Path
    output_dir: Path
    primary_label: str
    baseline_run: Path | None = None
    baseline_label: str = "Baseline control"
    plot_style: ReportPlotStyle = field(default_factory=ReportPlotStyle)
    manifest: dict[str, Any] = field(default_factory=dict)
    sections: list[str] = field(default_factory=list)
    written_paths: list[Path] = field(default_factory=list)

    def write_csv(self, relative_path: str | Path, rows: Sequence[Mapping[str, Any]]) -> Path:
        """Write one CSV artifact beneath the report directory."""
        path = self.output_dir / Path(relative_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not rows:
            path.write_text("", encoding="utf-8")
            self.written_paths.append(path)
            return path
        fieldnames: list[str] = []
        for row in rows:
            for key in row.keys():
                if key not in fieldnames:
                    fieldnames.append(str(key))
        with path.open("w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        self.written_paths.append(path)
        return path

    def add_section(self, title: str, body_lines: Sequence[str]) -> None:
        """Append one markdown section to the final report."""
        lines = [f"## {title}", ""]
        lines.extend(body_lines)
        lines.append("")
        self.sections.append("\n".join(lines))


@dataclass(frozen=True)
class CheckpointMetricRecord:
    """One metric sample from a checkpointed training iteration."""

    training_iteration: int
    metric: str
    metric_value: float
    checkpoint_dir_name: str
    checkpoint_path: str
    aux_metrics: Mapping[str, Any] = field(default_factory=dict)

    def as_row(self) -> dict[str, Any]:
        row = {
            "training_iteration": self.training_iteration,
            "metric": self.metric,
            "metric_value": self.metric_value,
            "checkpoint_dir_name": self.checkpoint_dir_name,
            "checkpoint_path": self.checkpoint_path,
        }
        row.update(dict(self.aux_metrics))
        return row


@dataclass(frozen=True)
class EventSeriesArtifact:
    """Typed event-series artifact for comparisons and exports."""

    label: str
    source_path: Path
    event_id: str
    rows: tuple[dict[str, Any], ...]
    time_column: str
    value_column: str
    delta_column: str | None = None

    @property
    def final_value(self) -> float:
        return float(self.rows[-1][self.value_column])


@dataclass(frozen=True)
class RunSummaryData:
    """Structured summary payload for one training run."""

    algorithm: str | None
    framework: str | None
    model_hidden_layers: Sequence[int] | None
    model_activation: str | None
    model_details: Mapping[str, Any]
    experiment_id: str | None
    run_id: str | None
    training_iterations_target: int | None
    training_iteration_last: int | None
    train_batch_size_per_learner: int | None
    minibatch_size: int | None
    num_epochs: int | None
    training_details: Mapping[str, Any]
    control_interval_sec: int | None
    reward_mode: str | None
    reward_scale: float | None
    reward_fn: str | None
    observation_spec_rows: tuple[dict[str, str], ...]
    control_specs: tuple[Any, ...]
    action_settings: Mapping[str, Any]
    multi_agent: Mapping[str, Any]
