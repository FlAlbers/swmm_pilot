"""Composable report facade built on typed loaders and plot helpers."""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
import json as _json

from swmm_pilot._json import _write_json

from .report_loaders import (
    load_checkpoint_metric_records,
    load_event_metric_rows,
    load_event_series_artifact,
    load_report_spec,
    load_run_manifest,
    load_run_summary_data,
    parse_time_or_none,
    write_report_spec,
)
from .report_models import ReportBlockSpec, ReportContext, ReportPlotStyle, RunSummaryData
from .report_plots import (
    plot_checkpoint_metric_trajectory,
    plot_checkpoint_ranking,
    plot_event_final_value_bars,
    plot_event_series_comparison,
)


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PRIMARY_METRIC = "val/aggregate/cso_volume_sum"
DEFAULT_EVENT_ARTIFACT_SUBDIR = "artifacts/eval"
DEFAULT_TIME_COLUMN = "swmm_time"
DEFAULT_VALUE_COLUMN = "total_flood_vol"
DEFAULT_DELTA_COLUMN = "delta_total_flood_vol"
DEFAULT_VALUE_LABEL = "CSO Volume [m3]"
DEFAULT_PRECIP_COLUMN = "precip_mmph"


def build_run_report(
    run_root: str | Path,
    *,
    output_dir: str | Path | None = None,
    blocks: Sequence[ReportBlockSpec] | None = None,
    primary_label: str | None = None,
    baseline_run: str | Path | None = None,
    baseline_label: str = "Baseline control",
    plot_style: Mapping[str, Any] | None = None,
) -> Path:
    """Build one report directory and markdown file for a run root."""
    resolved_run_root = Path(run_root).resolve()
    resolved_output_dir = (
        Path(output_dir).resolve()
        if output_dir is not None
        else (resolved_run_root / "report").resolve()
    )
    resolved_output_dir.mkdir(parents=True, exist_ok=True)
    context = ReportContext(
        run_root=resolved_run_root,
        output_dir=resolved_output_dir,
        primary_label=primary_label or resolved_run_root.name,
        baseline_run=Path(baseline_run).resolve() if baseline_run is not None else None,
        baseline_label=baseline_label,
        plot_style=_resolve_plot_style(plot_style),
    )
    context.manifest = load_run_manifest(resolved_run_root)
    block_specs = tuple(blocks or _default_blocks())
    spec_path = write_report_spec(
        resolved_output_dir / "report_spec.json",
        run_root=resolved_run_root,
        output_dir=resolved_output_dir,
        primary_label=context.primary_label,
        baseline_run=context.baseline_run,
        baseline_label=context.baseline_label,
        blocks=block_specs,
        plot_style={
            "font_scale": context.plot_style.font_scale,
            "figure_scale": context.plot_style.figure_scale,
        },
    )
    context.written_paths.append(spec_path)
    for spec in block_specs:
        try:
            renderer = _REPORT_BLOCKS[spec.block_type]
        except KeyError as exc:
            raise ValueError(f"Unsupported report block: {spec.block_type}") from exc
        renderer(context, dict(spec.params))

    report_path = resolved_output_dir / "report.md"
    header = [
        f"# Run Report: {context.primary_label}",
        "",
        f"- run_root: `{resolved_run_root}`",
        f"- generated_at: `{datetime.now().isoformat(timespec='seconds')}`",
        f"- report_spec: `report_spec.json`",
        "",
    ]
    report_path.write_text("\n".join(header + context.sections), encoding="utf-8")
    context.written_paths.append(report_path)
    return report_path


def build_run_report_from_spec(spec_path: str | Path) -> Path:
    """Build one run report from a saved JSON report spec."""
    spec = load_report_spec(spec_path)
    blocks = [ReportBlockSpec(item["block_type"], item.get("params", {})) for item in spec["blocks"]]
    return build_run_report(
        spec["run_root"],
        output_dir=spec.get("output_dir"),
        blocks=blocks,
        primary_label=spec.get("primary_label"),
        baseline_run=spec.get("baseline_run"),
        baseline_label=spec.get("baseline_label", "Baseline control"),
        plot_style=spec.get("plot_style"),
    )


def write_run_manifest(
    run_root: str | Path,
    *,
    algorithm: str,
    algorithm_name: str | None = None,
    run_type: str,
    experiment_id: str | None,
    run_id: str | None,
    framework: str | None = None,
    model_hidden_layers: Sequence[int] | None = None,
    model_activation: str | None = None,
    model_details: Mapping[str, Any] | None = None,
    training: Mapping[str, Any] | None = None,
    env_config: Mapping[str, Any] | None = None,
    reward_mode: str | None = None,
    reward_scale: float | None = None,
    action_settings: Sequence[Any] | Mapping[str, Any] | None = None,
    multi_agent: Mapping[str, Any] | None = None,
    episode_metric_specs: Sequence[Mapping[str, Any]] | None = None,
    metadata: Mapping[str, Any] | None = None,
    report_sources: Mapping[str, Any] | None = None,
) -> Path:
    """Persist one structured run manifest beside run artifacts."""
    env_payload = dict(env_config or {})
    payload = {
        "run_type": run_type,
        "algorithm": algorithm,
        "algorithm_name": algorithm_name,
        "framework": framework,
        "experiment_id": experiment_id,
        "run_id": run_id,
        "model": {
            "hidden_layers": list(model_hidden_layers or ()),
            "activation": model_activation,
            "details": dict(model_details or {}),
        },
        "training": dict(training or {}),
        "env_config": env_payload,
        "control_specs": list(env_payload.get("control_specs") or ()),
        "observation_spec": str(env_payload.get("observation_spec") or ""),
        "observation_spec_rows": _normalize_observation_spec_rows(
            metadata.get("observation_spec_rows") if metadata is not None else None
        ),
        "reward_fn": str(env_payload.get("reward_fn") or ""),
        "reward_mode": reward_mode,
        "reward_scale": reward_scale,
        "action_settings": action_settings,
        "multi_agent": dict(multi_agent or {}),
        "episode_metric_specs": list(episode_metric_specs or ()),
        "metadata": dict(metadata or {}),
        "report_sources": dict(report_sources or {}),
    }
    path = Path(run_root).resolve() / "run_manifest.json"
    _write_json(path, payload)
    return path


def _default_blocks() -> list[ReportBlockSpec]:
    return [
        ReportBlockSpec("run_summary"),
        ReportBlockSpec("reward_summary"),
        ReportBlockSpec("metric_trajectory", {"metric": DEFAULT_PRIMARY_METRIC}),
        ReportBlockSpec("checkpoint_ranking", {"metric": DEFAULT_PRIMARY_METRIC}),
        ReportBlockSpec("eval_event_overview"),
    ]


def _render_run_summary(context: ReportContext, params: Mapping[str, Any]) -> None:
    del params
    summary = load_run_summary_data(context.run_root, context.manifest)
    model_details_json = json.dumps(summary.model_details, sort_keys=True)
    training_details_json = json.dumps(summary.training_details, sort_keys=True)
    summary_rows = [
        {"field": "algorithm", "value": summary.algorithm},
        {"field": "framework", "value": summary.framework},
        {"field": "model_hidden_layers", "value": json.dumps(list(summary.model_hidden_layers or ()))},
        {"field": "model_activation", "value": summary.model_activation},
        {"field": "model_details", "value": model_details_json},
        {"field": "experiment_id", "value": summary.experiment_id},
        {"field": "run_id", "value": summary.run_id},
        {"field": "training_iterations_target", "value": summary.training_iterations_target},
        {"field": "training_iteration_last", "value": summary.training_iteration_last},
        {"field": "train_batch_size_per_learner", "value": summary.train_batch_size_per_learner},
        {"field": "minibatch_size", "value": summary.minibatch_size},
        {"field": "num_epochs", "value": summary.num_epochs},
        {"field": "training_details", "value": training_details_json},
        {"field": "control_interval_sec", "value": summary.control_interval_sec},
        {"field": "reward_mode", "value": summary.reward_mode},
        {"field": "reward_scale", "value": summary.reward_scale},
        {"field": "reward_fn", "value": summary.reward_fn},
        {"field": "control_specs", "value": json.dumps(list(summary.control_specs))},
        {"field": "action_settings", "value": json.dumps(summary.action_settings)},
        {"field": "multi_agent_enabled", "value": bool(summary.multi_agent.get("enabled"))},
        {"field": "agent_ids", "value": json.dumps(summary.multi_agent.get("agent_ids", []))},
        {"field": "policy_ids", "value": json.dumps(summary.multi_agent.get("policy_ids", []))},
        {"field": "policy_mapping_fn", "value": summary.multi_agent.get("policy_mapping_fn")},
        {"field": "policies_to_train", "value": json.dumps(summary.multi_agent.get("policies_to_train", []))},
        {"field": "policy_topology", "value": summary.multi_agent.get("policy_topology")},
    ]
    csv_path = context.write_csv("data/run_summary.csv", summary_rows)
    observation_csv_path = None
    if summary.observation_spec_rows:
        observation_csv_path = context.write_csv(
            "data/observation_spec.csv", list(summary.observation_spec_rows)
        )
    policy_rows = _policy_rows(summary)
    policy_csv_path = None
    if policy_rows:
        policy_csv_path = context.write_csv("data/policies.csv", policy_rows)
    body = [
        f"- algorithm: `{summary.algorithm}`",
        f"- framework: `{summary.framework}`",
        f"- hidden layers: `{_format_sequence(summary.model_hidden_layers)}`",
        f"- activation: `{summary.model_activation}`",
        (
            f"- model details: `{_truncate_value(model_details_json, max_len=220)}`"
            if summary.model_details
            else "- model details: `not available`"
        ),
        f"- experiment_id: `{summary.experiment_id}`",
        f"- run_id: `{summary.run_id}`",
        f"- target iterations: `{summary.training_iterations_target}`",
        f"- last recorded iteration: `{summary.training_iteration_last}`",
        f"- train batch size per learner: `{summary.train_batch_size_per_learner}`",
        f"- minibatch size: `{summary.minibatch_size}`",
        f"- num_epochs: `{summary.num_epochs}`",
        (
            f"- training details: `{_truncate_value(training_details_json, max_len=220)}`"
            if summary.training_details
            else "- training details: `not available`"
        ),
        f"- control interval seconds: `{summary.control_interval_sec}`",
        f"- reward mode: `{summary.reward_mode}`",
        f"- reward fn: `{_truncate_value(summary.reward_fn or '', max_len=220)}`",
        f"- control specs: `{len(summary.control_specs)}`",
        f"- multi-agent: `{bool(summary.multi_agent.get('enabled'))}`",
        f"- policy topology: `{summary.multi_agent.get('policy_topology')}`",
        f"- summary csv: `{csv_path.relative_to(context.output_dir)}`",
        (
            f"- observation table csv: `{observation_csv_path.relative_to(context.output_dir)}`"
            if observation_csv_path is not None
            else "- observation table csv: `not available`"
        ),
        (
            f"- policy table csv: `{policy_csv_path.relative_to(context.output_dir)}`"
            if policy_csv_path is not None
            else "- policy table csv: `not available`"
        ),
        *_observation_table_lines(summary.observation_spec_rows),
        *_model_details_lines(summary.model_details),
        *_training_details_lines(summary.training_details),
        *_policy_table_lines(policy_rows),
    ]
    context.add_section("Run Summary", body)


def _render_metric_trajectory(context: ReportContext, params: Mapping[str, Any]) -> None:
    metric = str(params.get("metric") or DEFAULT_PRIMARY_METRIC)
    section_title = str(params.get("section_title") or "Metric Trajectory")
    output_stem = str(params.get("output_stem") or "metric_trajectory")
    x_label = str(params.get("x_label") or "training iteration")
    y_label = str(params.get("y_label") or metric)
    plot_title = str(params.get("plot_title") or f"{y_label} by checkpoint")
    records = load_checkpoint_metric_records(context.run_root, metric=metric)
    if not records:
        context.add_section(section_title, [f"- No finite `{metric}` values found in `result.json`."])
        return
    ordered_rows = [item.as_row() for item in sorted(records, key=lambda row: row.training_iteration)]
    csv_path = context.write_csv(Path("data") / f"{output_stem}.csv", ordered_rows)
    plot_path = plot_checkpoint_metric_trajectory(
        records,
        output_path=context.output_dir / "plots" / f"{output_stem}.png",
        metric_label=metric,
        title=plot_title,
        x_label=x_label,
        y_label=y_label,
        font_scale=context.plot_style.font_scale,
        figure_scale=context.plot_style.figure_scale,
    )
    context.written_paths.append(plot_path)
    context.add_section(
        section_title,
        [
            f"- metric: `{metric}`",
            f"- trajectory csv: `{csv_path.relative_to(context.output_dir)}`",
            f"- plot: `{plot_path.relative_to(context.output_dir)}`",
            "",
            f"![Checkpoint metric trajectory]({plot_path.relative_to(context.output_dir).as_posix()})",
        ],
    )


def _render_reward_summary(context: ReportContext, params: Mapping[str, Any]) -> None:
    del params
    manifest = context.manifest
    metadata = dict(manifest.get("metadata") or {})
    reward_terms = list(metadata.get("report_reward_terms") or ())
    action_settings = manifest.get("action_settings")
    control_specs = manifest.get("control_specs") or ()
    rows = [
        {"field": "reward_mode", "value": manifest.get("reward_mode")},
        {"field": "reward_scale", "value": manifest.get("reward_scale")},
        {"field": "reward_fn", "value": manifest.get("reward_fn")},
        {"field": "control_spec_count", "value": len(control_specs)},
        {"field": "action_settings", "value": _json.dumps(action_settings, sort_keys=True)},
    ]
    for index, item in enumerate(reward_terms, start=1):
        rows.append({"field": f"reward_term_{index}", "value": str(item)})
    csv_path = context.write_csv("data/reward_summary.csv", rows)
    body = [
        f"- reward mode: `{manifest.get('reward_mode')}`",
        f"- reward scale: `{manifest.get('reward_scale')}`",
        f"- reward fn: `{_truncate_value(str(manifest.get('reward_fn') or ''), max_len=220)}`",
        f"- control spec count: `{len(control_specs)}`",
        f"- reward summary csv: `{csv_path.relative_to(context.output_dir)}`",
    ]
    if reward_terms:
        body.extend(["", "Reward terms:"])
        body.extend([f"- {item}" for item in reward_terms])
    context.add_section("Reward Summary", body)


def _render_checkpoint_ranking(context: ReportContext, params: Mapping[str, Any]) -> None:
    metric = str(params.get("metric") or DEFAULT_PRIMARY_METRIC)
    records = load_checkpoint_metric_records(context.run_root, metric=metric)
    if not records:
        context.add_section("Checkpoint Ranking", [f"- No finite `{metric}` values found in `result.json`."])
        return
    ranking_rows = [item.as_row() for item in records]
    ranking_path = context.write_csv("data/checkpoint_ranking.csv", ranking_rows)
    plot_path = plot_checkpoint_ranking(
        records,
        output_path=context.output_dir / "plots" / "checkpoint_ranking.png",
        metric_label=metric,
        font_scale=context.plot_style.font_scale,
        figure_scale=context.plot_style.figure_scale,
    )
    context.written_paths.append(plot_path)
    best = min(records, key=lambda row: float(row.metric_value))
    context.add_section(
        "Checkpoint Ranking",
        [
            f"- metric: `{metric}`",
            f"- best iteration: `{best.training_iteration}`",
            f"- best metric value: `{best.metric_value}`",
            f"- ranking csv: `{ranking_path.relative_to(context.output_dir)}`",
            f"- plot: `{plot_path.relative_to(context.output_dir)}`",
            "",
            f"![Checkpoint ranking plot]({plot_path.relative_to(context.output_dir).as_posix()})",
        ],
    )


def _render_eval_event_overview(context: ReportContext, params: Mapping[str, Any]) -> None:
    event_specs = _load_eval_event_specs(context.run_root)
    if not event_specs:
        context.add_section("Eval Event Overview", ["- No `scenario/eval_events.json` found or no eval events recorded."])
        return
    comparison_specs = _resolve_comparison_specs(context, params)
    section_title = str(params.get("section_title") or "Eval Event Overview")
    artifact_subdir = str(params.get("artifact_subdir") or DEFAULT_EVENT_ARTIFACT_SUBDIR)
    value_column = str(params.get("value_column") or DEFAULT_VALUE_COLUMN)
    value_label = str(params.get("value_label") or _default_value_label_for_column(value_column))
    plot_title = str(params.get("plot_title") or _default_plot_title_for_column(value_column))
    precip_column = str(params.get("precip_column") or DEFAULT_PRECIP_COLUMN)
    baseline_artifact_subdir = str(params.get("baseline_artifact_subdir") or artifact_subdir)
    series_labels = [spec["label"] for spec in comparison_specs] + [context.primary_label]

    event_rows: list[dict[str, Any]] = []
    plot_paths: list[Path] = []
    missing_primary_artifacts: list[str] = []
    for spec in event_specs:
        try:
            primary_artifact = load_event_series_artifact(
                context.run_root,
                event_id=spec["event_id"],
                label=context.primary_label,
                artifact_subdir=artifact_subdir,
                time_column=DEFAULT_TIME_COLUMN,
                value_column=value_column,
                delta_column=None,
            )
        except (FileNotFoundError, ValueError):
            missing_primary_artifacts.append(str(spec["event_id"]))
            continue
        filtered_primary = _filter_event_window(
            primary_artifact.rows,
            window_start=spec["window_start"],
            window_end=spec["window_end"],
        )
        comparison_rows_by_label: dict[str, tuple[dict[str, Any], ...]] = {}
        for comparison_spec in comparison_specs:
            try:
                comparison_artifact = load_event_series_artifact(
                    comparison_spec["run_root"],
                    event_id=spec["event_id"],
                    label=str(comparison_spec["label"]),
                    artifact_subdir=str(comparison_spec.get("artifact_subdir") or baseline_artifact_subdir),
                    time_column=DEFAULT_TIME_COLUMN,
                    value_column=value_column,
                    delta_column=None,
                )
                filtered_comparison = _filter_event_window(
                    comparison_artifact.rows,
                    window_start=spec["window_start"],
                    window_end=spec["window_end"],
                )
                if filtered_comparison:
                    comparison_rows_by_label[str(comparison_spec["label"])] = filtered_comparison
            except Exception:
                continue
        if not filtered_primary:
            continue
        plot_path = context.output_dir / "plots" / f"{_slug(spec['event_id'])}_event_overview.png"
        _plot_event_value_with_precip(
            primary_rows=filtered_primary,
            comparison_rows_by_label=comparison_rows_by_label,
            output_path=plot_path,
            event_label=str(spec["event_label"]),
            value_column=value_column,
            value_label=value_label,
            plot_title=plot_title,
            precip_column=precip_column,
            primary_label=context.primary_label,
            font_scale=context.plot_style.font_scale,
            figure_scale=context.plot_style.figure_scale,
        )
        plot_paths.append(plot_path)
        precip_sum_mm = _event_precip_sum_mm(filtered_primary, precip_column=precip_column)
        series_final_values = {
            label: float(rows[-1][value_column])
            for label, rows in comparison_rows_by_label.items()
        }
        series_final_values[context.primary_label] = float(filtered_primary[-1][value_column])
        event_row: dict[str, Any] = {
            "event_id": spec["event_id"],
            "event_label": spec["event_label"],
            "window_start": spec["window_start"].isoformat(sep=" "),
            "window_end": spec["window_end"].isoformat(sep=" "),
            "precip_sum_mm": precip_sum_mm,
            "plot_path": str(plot_path),
        }
        for label in series_labels:
            event_row[f"final_value_{_slug(label)}"] = series_final_values.get(label)
        event_rows.append(event_row)
    if not event_rows:
        body = ["- No usable eval event artifacts were found."]
        if missing_primary_artifacts:
            preview = ", ".join(f"`{event_id}`" for event_id in missing_primary_artifacts[:5])
            suffix = " ..." if len(missing_primary_artifacts) > 5 else ""
            body.append(
                "- missing primary event csv artifacts for: "
                f"{preview}{suffix}"
            )
        context.add_section("Eval Event Overview", body)
        return
    summary_csv = context.write_csv("data/eval_event_overview.csv", event_rows)
    bars_path = context.output_dir / "plots" / "eval_event_overview_bars.png"
    _plot_event_overview_bars(
        event_rows,
        output_path=bars_path,
        series_labels=series_labels,
        value_label=value_label,
        plot_title=plot_title,
        font_scale=context.plot_style.font_scale,
        figure_scale=context.plot_style.figure_scale,
    )
    plot_paths.append(bars_path)
    context.written_paths.extend(plot_paths)
    body = [
        f"- event count: `{len(event_rows)}`",
        f"- overview csv: `{summary_csv.relative_to(context.output_dir)}`",
        f"- overview bar plot: `{bars_path.relative_to(context.output_dir)}`",
        "",
        f"![Eval event overview bars]({bars_path.relative_to(context.output_dir).as_posix()})",
        "",
    ]
    if missing_primary_artifacts:
        preview = ", ".join(f"`{event_id}`" for event_id in missing_primary_artifacts[:5])
        suffix = " ..." if len(missing_primary_artifacts) > 5 else ""
        body.extend(
            [
                "- skipped events without matching primary eval csv artifacts: "
                f"{preview}{suffix}",
                "",
            ]
        )
    for row in event_rows:
        plot_rel = Path(str(row["plot_path"])).relative_to(context.output_dir)
        body.extend(
            [
                f"### {row['event_id']}",
                f"- event label: `{row['event_label']}`",
                f"- precipitation sum: `{float(row['precip_sum_mm']):.2f} mm`",
                f"- window: `{row['window_start']}` to `{row['window_end']}`",
                *_event_final_value_lines(row, series_labels),
                f"![{row['event_id']}]({plot_rel.as_posix()})",
                "",
            ]
        )
    context.add_section(section_title, body)


def _render_precip_event_map(context: ReportContext, params: Mapping[str, Any]) -> None:
    metadata = dict(context.manifest.get("metadata") or {})
    catalog_path = Path(
        str(
            params.get("catalog_path")
            or metadata.get("event_catalog_path")
            or ""
        )
    ).resolve()
    if not str(catalog_path).strip() or not catalog_path.exists():
        context.add_section(
            str(params.get("section_title") or "Precipitation Event Map"),
            ["- No event catalog path was found in the report spec or run manifest metadata."],
        )
        return

    train_event_ids = tuple(str(item) for item in (metadata.get("train_event_ids") or ()))
    eval_event_ids = tuple(str(item) for item in (metadata.get("eval_event_ids") or ()))
    if not train_event_ids and not eval_event_ids:
        train_event_ids, eval_event_ids = _load_split_event_ids_from_scenario(context.run_root)

    catalog = _json.loads(catalog_path.read_text(encoding="utf-8"))
    catalog_rows = {
        str(item.get("event_id") or ""): item
        for item in catalog.get("events", [])
        if str(item.get("event_id") or "").strip()
    }

    rows: list[dict[str, Any]] = []
    rows.extend(_build_precip_event_rows(train_event_ids, catalog_rows, split_label="Train"))
    rows.extend(_build_precip_event_rows(eval_event_ids, catalog_rows, split_label="Validation"))
    if not rows:
        context.add_section(
            str(params.get("section_title") or "Precipitation Event Map"),
            ["- No train or validation events could be matched against the event catalog."],
        )
        return

    csv_path = context.write_csv("data/precip_event_map.csv", rows)
    plot_path = context.output_dir / "plots" / "precip_event_map.png"
    font_scale = _coerce_positive_float(params.get("font_scale"), default=context.plot_style.font_scale)
    figure_scale = _coerce_positive_float(params.get("figure_scale"), default=context.plot_style.figure_scale)
    _plot_precip_event_map(
        rows,
        output_path=plot_path,
        title=str(params.get("plot_title") or "Training and Validation Rain Events"),
        x_label=str(params.get("x_label") or "Maximum Precipitation Intensity [mm/h]"),
        y_label=str(params.get("y_label") or "Total Precipitation [mm]"),
        font_scale=font_scale,
        figure_scale=figure_scale,
    )
    context.written_paths.append(plot_path)
    context.add_section(
        str(params.get("section_title") or "Precipitation Event Map"),
        [
            f"- train events: `{sum(1 for row in rows if row['split'] == 'Train')}`",
            f"- validation events: `{sum(1 for row in rows if row['split'] == 'Validation')}`",
            f"- catalog path: `{catalog_path}`",
            f"- event csv: `{csv_path.relative_to(context.output_dir)}`",
            f"- plot: `{plot_path.relative_to(context.output_dir)}`",
            "",
            f"![Precipitation event map]({plot_path.relative_to(context.output_dir).as_posix()})",
        ],
    )


def _render_event_metrics_overview(context: ReportContext, params: Mapping[str, Any]) -> None:
    comparison_run, comparison_label = _resolve_comparison_run_and_label(
        context,
        params,
        require=True,
    )
    source_config = _event_metric_source_config(context.manifest, params)
    metric_column = str(source_config["metric_column"])
    table_path = str(source_config["table_path"])
    event_id_column = str(source_config.get("event_id_column") or "event_id")
    primary_rows = load_event_metric_rows(
        context.run_root,
        metric_column=metric_column,
        dataset_label=context.primary_label,
        table_path=table_path,
        event_id_column=event_id_column,
    )
    baseline_rows = load_event_metric_rows(
        comparison_run,
        metric_column=metric_column,
        dataset_label=comparison_label,
        table_path=table_path,
        event_id_column=event_id_column,
    )
    baseline_by_event = {str(row["event_id"]): row for row in baseline_rows if row.get("event_id")}
    comparison_rows: list[dict[str, Any]] = []
    for primary_row in primary_rows:
        event_id = str(primary_row.get("event_id") or "")
        if not event_id or event_id not in baseline_by_event:
            continue
        baseline_row = baseline_by_event[event_id]
        primary_value = primary_row.get("metric_value")
        baseline_value = baseline_row.get("metric_value")
        comparison_rows.append(
            {
                "event_id": event_id,
                "baseline_metric_value": baseline_value,
                "primary_metric_value": primary_value,
                "delta_vs_baseline": (
                    None if baseline_value is None or primary_value is None else primary_value - baseline_value
                ),
            }
        )
    csv_path = context.write_csv("data/event_metrics_overview.csv", comparison_rows)
    context.add_section(
        "Event Metrics Overview",
        [
            f"- metric column: `{metric_column}`",
            f"- source table: `{table_path}`",
            f"- shared event count: `{len(comparison_rows)}`",
            f"- overview csv: `{csv_path.relative_to(context.output_dir)}`",
        ],
    )


def _render_event_comparison(context: ReportContext, params: Mapping[str, Any]) -> None:
    comparison_specs = _resolve_comparison_specs(context, params, require=True)
    event_id = str(params.get("event_id") or "").strip()
    if not event_id:
        raise ValueError("event_comparison block requires event_id")
    artifact_subdir = str(params.get("artifact_subdir") or DEFAULT_EVENT_ARTIFACT_SUBDIR)
    time_column = str(params.get("time_column") or DEFAULT_TIME_COLUMN)
    value_column = str(params.get("value_column") or DEFAULT_VALUE_COLUMN)
    delta_column = params.get("delta_column", DEFAULT_DELTA_COLUMN)
    if delta_column is not None:
        delta_column = str(delta_column)
    value_label = str(params.get("value_label") or _default_value_label_for_column(value_column))
    write_viewer_launchers = bool(params.get("write_viewer_launchers", False))

    primary_artifact = load_event_series_artifact(
        context.run_root,
        event_id=event_id,
        label=context.primary_label,
        artifact_subdir=artifact_subdir,
        time_column=time_column,
        value_column=value_column,
        delta_column=delta_column,
    )
    artifacts = [primary_artifact]
    artifacts.extend(
        load_event_series_artifact(
            spec["run_root"],
            event_id=event_id,
            label=str(spec["label"]),
            artifact_subdir=str(spec.get("artifact_subdir") or artifact_subdir),
            time_column=time_column,
            value_column=value_column,
            delta_column=delta_column,
        )
        for spec in comparison_specs
    )
    timeseries_plot = plot_event_series_comparison(
        artifacts,
        output_path=context.output_dir / "plots" / f"{_slug(event_id)}_series.png",
        title=f"{value_label} comparison ({event_id})",
        value_label=value_label,
        font_scale=context.plot_style.font_scale,
        figure_scale=context.plot_style.figure_scale,
    )
    bar_plot = plot_event_final_value_bars(
        artifacts,
        output_path=context.output_dir / "plots" / f"{_slug(event_id)}_final.png",
        title=f"Final {value_label.lower()} ({event_id})",
        value_label=value_label,
        font_scale=context.plot_style.font_scale,
        figure_scale=context.plot_style.figure_scale,
    )
    timeseries_csv = _write_event_timeseries_csv(
        context,
        artifacts=artifacts,
        event_id=event_id,
    )
    summary_csv = _write_event_summary_csv(
        context,
        artifacts=artifacts,
        event_id=event_id,
    )
    viewer_lines: list[str] = []
    if write_viewer_launchers:
        for artifact in artifacts:
            launcher = _write_viewer_launcher(
                context.output_dir / "viewer_launchers" / f"{_slug(event_id)}_{_slug(artifact.label)}_viewer.bat",
                artifact.source_path,
            )
            viewer_lines.append(f"- {artifact.label} viewer: [{launcher.name}]({launcher})")
    context.written_paths.extend([timeseries_plot, bar_plot, timeseries_csv, summary_csv])
    context.add_section(
        str(params.get("section_title") or f"Event Comparison {event_id}"),
        [
            *_artifact_source_lines(artifacts),
            f"- value column: `{value_column}`",
            f"- time column: `{time_column}`",
            f"- timeseries csv: `{timeseries_csv.relative_to(context.output_dir)}`",
            f"- summary csv: `{summary_csv.relative_to(context.output_dir)}`",
            f"- timeseries plot: `{timeseries_plot.relative_to(context.output_dir)}`",
            f"- bar plot: `{bar_plot.relative_to(context.output_dir)}`",
            *viewer_lines,
            "",
            f"![Series comparison]({timeseries_plot.relative_to(context.output_dir).as_posix()})",
            "",
            f"![Final value comparison]({bar_plot.relative_to(context.output_dir).as_posix()})",
        ],
    )


def _render_eval_event_comparisons(context: ReportContext, params: Mapping[str, Any]) -> None:
    _resolve_comparison_specs(context, params, require=True)
    event_specs = _load_eval_event_specs(context.run_root)
    if not event_specs:
        context.add_section(
            "Eval Event Comparisons",
            ["- No `scenario/eval_events.json` found or no eval events recorded."],
        )
        return
    write_viewer_launchers = bool(params.get("write_viewer_launchers", False))
    for spec in event_specs:
        comparison_params = dict(params)
        comparison_params["event_id"] = spec["event_id"]
        comparison_params["write_viewer_launchers"] = write_viewer_launchers
        _render_event_comparison(context, comparison_params)


def _write_event_timeseries_csv(
    context: ReportContext,
    *,
    artifacts,
    event_id: str,
) -> Path:
    rows: list[dict[str, Any]] = []
    for artifact in artifacts:
        for row in artifact.rows:
            payload = {
                "dataset": artifact.label,
                "event_id": event_id,
                "time": row.get(artifact.time_column),
                "value": row.get(artifact.value_column),
            }
            if artifact.delta_column is not None:
                payload["delta"] = row.get(artifact.delta_column)
            rows.append(payload)
    return context.write_csv(f"data/{_slug(event_id)}_timeseries.csv", rows)


def _write_event_summary_csv(
    context: ReportContext,
    *,
    artifacts,
    event_id: str,
) -> Path:
    rows = [
        {
            "dataset": artifact.label,
            "event_id": event_id,
            "final_value": artifact.final_value,
            "steps": len(artifact.rows),
            "source_path": str(artifact.source_path),
        }
        for artifact in artifacts
    ]
    return context.write_csv(f"data/{_slug(event_id)}_summary.csv", rows)


def _normalize_observation_spec_rows(rows: Any) -> list[dict[str, str]]:
    if not rows:
        return []
    normalized: list[dict[str, str]] = []
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        normalized.append(
            {
                "domain": str(row.get("domain") or ""),
                "id": str(row.get("id") or ""),
                "attributes": str(row.get("attributes") or ""),
                "feature_label": str(row.get("feature_label") or ""),
                "source": str(row.get("source") or ""),
                "transform": str(row.get("transform") or ""),
                "scale": str(row.get("scale") or ""),
                "center": str(row.get("center") or ""),
                "clip": str(row.get("clip") or ""),
            }
        )
    return normalized


def _load_eval_event_specs(run_root: Path) -> list[dict[str, Any]]:
    path = run_root / "scenario" / "eval_events.json"
    if not path.exists():
        return []
    payload = _json.loads(path.read_text(encoding="utf-8"))
    specs: list[dict[str, Any]] = []
    for item in payload.get("events", []):
        options = dict(item.get("input_overrides", {}).get("options", {}))
        if not options:
            continue
        window_start = _parse_override_datetime(options, "START_DATE", "START_TIME")
        window_end = _parse_override_datetime(options, "END_DATE", "END_TIME")
        specs.append(
            {
                "event_id": str(item["event_id"]),
                "event_label": window_start.strftime("%d.%m.%Y"),
                "window_start": window_start,
                "window_end": window_end,
            }
        )
    return specs


def _parse_override_datetime(options: Mapping[str, Any], date_key: str, time_key: str) -> datetime:
    return datetime.strptime(
        f"{options[date_key]} {options[time_key]}",
        "%m/%d/%Y %H:%M:%S",
    )


def _filter_event_window(
    rows: Sequence[Mapping[str, Any]],
    *,
    window_start: datetime,
    window_end: datetime,
) -> tuple[dict[str, Any], ...]:
    filtered: list[dict[str, Any]] = []
    for row in rows:
        swmm_time = parse_time_or_none(str(row.get(DEFAULT_TIME_COLUMN, "")))
        if swmm_time is None:
            continue
        if window_start <= swmm_time <= window_end:
            filtered.append(dict(row))
    return tuple(filtered)


def _event_precip_sum_mm(rows: Sequence[Mapping[str, Any]], *, precip_column: str) -> float:
    total_mm = 0.0
    for index, row in enumerate(rows):
        current_time = parse_time_or_none(str(row.get(DEFAULT_TIME_COLUMN, "")))
        if current_time is None:
            continue
        if index + 1 < len(rows):
            next_time = parse_time_or_none(str(rows[index + 1].get(DEFAULT_TIME_COLUMN, "")))
            minutes = (
                max((next_time - current_time).total_seconds() / 60.0, 0.0)
                if next_time is not None
                else 0.0
            )
        elif index > 0:
            previous_time = parse_time_or_none(str(rows[index - 1].get(DEFAULT_TIME_COLUMN, "")))
            minutes = (
                max((current_time - previous_time).total_seconds() / 60.0, 0.0)
                if previous_time is not None
                else 0.0
            )
        else:
            minutes = 0.0
        try:
            total_mm += float(row.get(precip_column, 0.0) or 0.0) * (minutes / 60.0)
        except Exception:
            continue
    return total_mm


def _plot_event_value_with_precip(
    *,
    primary_rows: Sequence[Mapping[str, Any]],
    comparison_rows_by_label: Mapping[str, Sequence[Mapping[str, Any]]],
    output_path: Path,
    event_label: str,
    value_column: str,
    value_label: str,
    plot_title: str,
    precip_column: str,
    primary_label: str,
    font_scale: float = 1.0,
    figure_scale: float = 1.0,
) -> None:
    plt = _import_pyplot()
    mdates = _import_mdates()
    primary_times = [parse_time_or_none(str(row.get(DEFAULT_TIME_COLUMN, ""))) for row in primary_rows]
    primary_times = [item for item in primary_times if item is not None]
    primary_values = [float(row[value_column]) for row in primary_rows]
    precip_values = [float(row.get(precip_column, 0.0) or 0.0) for row in primary_rows]
    fig, ax = plt.subplots(figsize=_scaled_figsize((11.0, 5.5), figure_scale))
    all_series_values: list[float] = []
    for index, (label, rows) in enumerate(comparison_rows_by_label.items()):
        series_times = [parse_time_or_none(str(row.get(DEFAULT_TIME_COLUMN, ""))) for row in rows]
        series_times = [item for item in series_times if item is not None]
        series_values = [float(row[value_column]) for row in rows]
        all_series_values.extend(series_values)
        ax.plot(
            series_times,
            series_values,
            color=_report_series_color(label, index=index + 1),
            linewidth=2.0,
            label=label,
        )
    ax.plot(
        primary_times,
        primary_values,
        color=_report_series_color(primary_label, index=0),
        linewidth=2.0,
        label=primary_label,
    )
    all_series_values.extend(primary_values)
    precip_sum_mm = _event_precip_sum_mm(primary_rows, precip_column=precip_column)
    _set_title_with_subtitle(
        ax,
        title=plot_title,
        subtitle=f"Event {event_label} - Precipitation {precip_sum_mm:.2f} mm",
        font_scale=font_scale,
    )
    ax.set_xlabel("Event Time", fontsize=_scaled_font(10, font_scale))
    ax.set_ylabel(value_label, fontsize=_scaled_font(10, font_scale))
    ax.tick_params(axis="both", labelsize=_scaled_font(10, font_scale))
    ax.grid(True, alpha=0.25)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    max_cso = max(all_series_values or [0.0])
    ax.set_ylim(0.0, max_cso * 1.14 if max_cso > 0.0 else 1.0)
    ax2 = ax.twinx()
    bar_width_days = 1.0 / (24.0 * 12.0) * 0.85
    ax2.bar(primary_times, precip_values, width=bar_width_days, color="#2563eb", alpha=0.22, label="Precipitation", align="center")
    ax2.set_ylabel("Precipitation [mm/h]", color="#2563eb", fontsize=_scaled_font(10, font_scale))
    ax2.tick_params(axis="y", colors="#2563eb", labelsize=_scaled_font(10, font_scale))
    max_precip = max(precip_values, default=0.0)
    ax2.set_ylim(0.0, max_precip * 1.14 if max_precip > 0.0 else 1.0)
    lines_1, labels_1 = ax.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper left", fontsize=_scaled_font(10, font_scale))
    fig.autofmt_xdate()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_event_overview_bars(
    event_rows: Sequence[Mapping[str, Any]],
    *,
    output_path: Path,
    series_labels: Sequence[str],
    value_label: str,
    plot_title: str,
    font_scale: float = 1.0,
    figure_scale: float = 1.0,
) -> None:
    plt = _import_pyplot()
    fig, ax = plt.subplots(figsize=_scaled_figsize((12.0, 5.8), figure_scale))
    labels = [str(row["event_label"]) for row in event_rows]
    positions = list(range(len(labels)))
    width = 0.8 / max(len(series_labels), 1)
    offset_start = -((len(series_labels) - 1) * width / 2.0)
    for index, series_label in enumerate(series_labels):
        series_values = [
            row.get(f"final_value_{_slug(series_label)}")
            for row in event_rows
        ]
        bar_positions = [position + offset_start + (index * width) for position in positions]
        ax.bar(
            bar_positions,
            [float(value) if value is not None else 0.0 for value in series_values],
            width=width,
            color=_report_series_color(series_label, index=index),
            label=series_label,
        )
    ax.set_title(f"Event Comparison {plot_title}", fontsize=_scaled_font(12, font_scale))
    ax.set_ylabel(value_label, fontsize=_scaled_font(10, font_scale))
    ax.set_xlabel("Evaluation Events", fontsize=_scaled_font(10, font_scale))
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=_scaled_font(10, font_scale))
    ax.tick_params(axis="y", labelsize=_scaled_font(10, font_scale))
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper left", fontsize=_scaled_font(10, font_scale))
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_precip_event_map(
    rows: Sequence[Mapping[str, Any]],
    *,
    output_path: Path,
    title: str,
    x_label: str,
    y_label: str,
    font_scale: float = 1.0,
    figure_scale: float = 1.0,
) -> None:
    plt = _import_pyplot()
    fig, ax = plt.subplots(figsize=_scaled_figsize((8.8, 6.8), figure_scale))
    split_order = ("Train", "Validation")
    split_colors = {
        "Train": "#1f77b4",
        "Validation": "#ff9900",
    }
    for split_label in split_order:
        split_rows = [row for row in rows if str(row.get("split")) == split_label]
        if not split_rows:
            continue
        ax.scatter(
            [float(row["peak_intensity_mm_per_hour"]) for row in split_rows],
            [float(row["total_precipitation_mm"]) for row in split_rows],
            s=_scaled_font(16, font_scale),
            color=split_colors[split_label],
            alpha=0.9,
            edgecolors="none",
            label=f"{split_label}: {len(split_rows)}",
        )
    ax.set_title(title, fontsize=_scaled_font(12, font_scale))
    ax.set_xlabel(x_label, fontsize=_scaled_font(10, font_scale))
    ax.set_ylabel(y_label, fontsize=_scaled_font(10, font_scale))
    ax.tick_params(axis="both", labelsize=_scaled_font(10, font_scale))
    ax.grid(True, alpha=0.2)
    ax.legend(loc="upper left", fontsize=_scaled_font(10, font_scale))
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _import_pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _import_mdates():
    import matplotlib.dates as mdates

    return mdates


def _set_title_with_subtitle(
    ax,
    *,
    title: str,
    subtitle: str,
    subtitle_fontsize: int = 10,
    font_scale: float = 1.0,
) -> None:
    ax.set_title(title, pad=22, fontsize=_scaled_font(12, font_scale))
    ax.text(
        0.5,
        1.01,
        subtitle,
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=_scaled_font(subtitle_fontsize, font_scale),
    )


def _resolve_plot_style(plot_style: Mapping[str, Any] | None) -> ReportPlotStyle:
    if plot_style is None:
        return ReportPlotStyle()
    raw_font_scale = plot_style.get("font_scale", 1.0)
    raw_figure_scale = plot_style.get("figure_scale", 1.0)
    try:
        font_scale = float(raw_font_scale)
    except (TypeError, ValueError):
        font_scale = 1.0
    try:
        figure_scale = float(raw_figure_scale)
    except (TypeError, ValueError):
        figure_scale = 1.0
    return ReportPlotStyle(
        font_scale=max(font_scale, 0.1),
        figure_scale=max(figure_scale, 0.1),
    )


def _scaled_font(base_size: int | float, font_scale: float) -> float:
    return float(base_size) * max(float(font_scale), 0.1)


def _scaled_figsize(base_size: tuple[float, float], figure_scale: float) -> tuple[float, float]:
    scale = max(float(figure_scale), 0.1)
    return (base_size[0] * scale, base_size[1] * scale)


def _coerce_positive_float(value: Any, *, default: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return max(parsed, 0.1)


def _load_split_event_ids_from_scenario(run_root: Path) -> tuple[tuple[str, ...], tuple[str, ...]]:
    scenario_dir = run_root / "scenario"
    train_ids = _load_event_ids_from_file(scenario_dir / "train_events.json")
    eval_ids = _load_event_ids_from_file(scenario_dir / "eval_events.json")
    return train_ids, eval_ids


def _load_event_ids_from_file(path: Path) -> tuple[str, ...]:
    if not path.exists():
        return ()
    payload = _json.loads(path.read_text(encoding="utf-8"))
    return tuple(
        str(item.get("event_id") or "")
        for item in payload.get("events", [])
        if str(item.get("event_id") or "").strip()
    )


def _build_precip_event_rows(
    event_ids: Sequence[str],
    catalog_rows: Mapping[str, Mapping[str, Any]],
    *,
    split_label: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for event_id in event_ids:
        catalog_row = catalog_rows.get(str(event_id))
        if not catalog_row:
            continue
        rows.append(
            {
                "event_id": str(event_id),
                "split": split_label,
                "peak_intensity_mm_per_hour": catalog_row.get("peak_intensity_mm_per_hour"),
                "total_precipitation_mm": catalog_row.get("avg_depth_mm"),
                "duration_hours": catalog_row.get("duration_hours"),
                "rain_start": catalog_row.get("rain_start"),
                "rain_end": catalog_row.get("rain_end"),
            }
        )
    return rows


def _event_metric_source_config(
    manifest: Mapping[str, Any],
    params: Mapping[str, Any],
) -> dict[str, Any]:
    config = dict(_nested_get(manifest, "report_sources", "event_metrics") or {})
    config.update({str(key): value for key, value in dict(params).items() if value is not None})
    if not str(config.get("table_path") or "").strip():
        raise ValueError(
            "event_metrics_overview requires an explicit event-metric source. "
            "Set block param `table_path` or declare `report_sources.event_metrics.table_path` "
            "in the run manifest."
        )
    if not str(config.get("metric_column") or "").strip():
        raise ValueError(
            "event_metrics_overview requires `metric_column`. "
            "Set it in block params or manifest report_sources.event_metrics."
        )
    if not str(config.get("event_id_column") or "").strip():
        config["event_id_column"] = "event_id"
    return config


def _policy_rows(summary: RunSummaryData) -> list[dict[str, Any]]:
    if not summary.multi_agent or not summary.multi_agent.get("enabled"):
        return []
    policy_ids = list(summary.multi_agent.get("policy_ids") or ())
    policies_to_train = set(str(item) for item in (summary.multi_agent.get("policies_to_train") or ()))
    return [
        {
            "policy_id": policy_id,
            "trainable": policy_id in policies_to_train,
            "topology": summary.multi_agent.get("policy_topology"),
        }
        for policy_id in policy_ids
    ]


def _nested_get(mapping: Mapping[str, Any], *keys: str) -> Any:
    value: Any = mapping
    for key in keys:
        if not isinstance(value, Mapping):
            return None
        value = value.get(key)
    return value


def _observation_table_lines(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    if not rows:
        return []
    has_transforms = any(row.get("transform") for row in rows)
    if not has_transforms:
        lines = ["", "Observation table:", "", "| domain | id | attributes |", "| --- | --- | --- |"]
        for row in rows:
            lines.append(f"| {row['domain']} | {row['id']} | {row['attributes']} |")
        return lines
    lines = [
        "",
        "Observation table:",
        "",
        "| feature | source | transform | scale | center | clip |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        feature = row.get("feature_label") or ".".join(
            item for item in (row.get("domain"), row.get("id"), row.get("attributes")) if item
        )
        lines.append(
            f"| {feature} | {row.get('source') or ''} | {row.get('transform') or ''} | "
            f"{row.get('scale') or ''} | {row.get('center') or ''} | {row.get('clip') or ''} |"
        )
    return lines


def _policy_table_lines(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    if not rows:
        return []
    lines = ["", "Policy table:", "", "| policy_id | trainable | topology |", "| --- | --- | --- |"]
    for row in rows:
        lines.append(f"| {row.get('policy_id')} | {row.get('trainable')} | {row.get('topology')} |")
    return lines


def _model_details_lines(model_details: Mapping[str, Any]) -> list[str]:
    if not model_details:
        return []
    lines = ["", "Model details:", ""]
    for key, value in model_details.items():
        lines.append(f"- {key}: `{_truncate_value(json.dumps(value, sort_keys=True), max_len=220)}`")
    return lines


def _training_details_lines(training_details: Mapping[str, Any]) -> list[str]:
    if not training_details:
        return []
    lines = ["", "Training details:", ""]
    for key, value in training_details.items():
        lines.append(f"- {key}: `{_truncate_value(json.dumps(value, sort_keys=True), max_len=220)}`")
    return lines


def _write_viewer_launcher(output_path: Path, source_csv_path: Path) -> Path:
    episode_base_path = source_csv_path.with_suffix("").resolve()
    script = "\n".join(
        [
            "@echo off",
            "setlocal",
            f'cd /d "{REPO_ROOT}"',
            f'"{Path(sys.executable).resolve()}" -m swmm_pilot.viewer --episode-path "{episode_base_path}" --mode mp4',
            "",
        ]
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(script, encoding="utf-8")
    return output_path.resolve()


def _resolve_comparison_run_and_label(
    context: ReportContext,
    params: Mapping[str, Any],
    *,
    require: bool = False,
) -> tuple[Path | None, str]:
    compare_run = params.get("compare_run")
    compare_label = str(params.get("compare_label") or context.baseline_label or "Baseline control")
    resolved_run = (
        Path(str(compare_run)).resolve()
        if compare_run not in (None, "")
        else context.baseline_run
    )
    if require and resolved_run is None:
        raise ValueError("comparison block requires compare_run or context baseline_run")
    return resolved_run, compare_label


def _resolve_comparison_specs(
    context: ReportContext,
    params: Mapping[str, Any],
    *,
    require: bool = False,
) -> list[dict[str, Any]]:
    raw_specs = params.get("comparison_runs")
    specs: list[dict[str, Any]] = []
    if isinstance(raw_specs, Sequence) and not isinstance(raw_specs, (str, bytes, bytearray)):
        for item in raw_specs:
            if not isinstance(item, Mapping):
                continue
            run_value = item.get("run") or item.get("compare_run")
            if run_value in (None, ""):
                continue
            specs.append(
                {
                    "run_root": Path(str(run_value)).resolve(),
                    "label": str(item.get("label") or item.get("compare_label") or "Comparison"),
                    "artifact_subdir": item.get("artifact_subdir"),
                }
            )
    if not specs:
        compare_run, compare_label = _resolve_comparison_run_and_label(
            context,
            params,
            require=require,
        )
        if compare_run is not None:
            specs.append(
                {
                    "run_root": compare_run,
                    "label": compare_label,
                    "artifact_subdir": params.get("artifact_subdir"),
                }
            )
    if require and not specs:
        raise ValueError("comparison block requires one or more comparison runs")
    return specs


def _artifact_source_lines(artifacts: Sequence[Any]) -> list[str]:
    return [f"- {artifact.label}: `{artifact.source_path}`" for artifact in artifacts]


def _event_final_value_lines(row: Mapping[str, Any], series_labels: Sequence[str]) -> list[str]:
    lines: list[str] = []
    for label in series_labels:
        value = row.get(f"final_value_{_slug(label)}")
        if value is None:
            lines.append(f"- {label} final value: `not available`")
        else:
            lines.append(f"- {label} final value: `{float(value):.2f}`")
    return lines


def _report_series_color(label: str, *, index: int) -> str:
    normalized = str(label).strip().lower()
    if "baseline" in normalized:
        return "#000000"
    if index == 0:
        return "#d62728"
    colors = (
        "#0072b2",
        "#009e73",
        "#e69f00",
        "#cc79a7",
        "#56b4e9",
        "#d55e00",
    )
    return colors[(index - 1) % len(colors)]


def _default_value_label_for_column(value_column: str) -> str:
    normalized = str(value_column).strip().lower()
    if normalized == "total_flood_vol":
        return "Total Flood Volume [m3]"
    if normalized == "delta_total_flood_vol":
        return "Total Flood Volume Delta [m3]"
    if normalized == "cso_flood_vol":
        return "CSO Volume [m3]"
    if normalized == "delta_cso_flood_vol":
        return "CSO Volume Delta [m3]"
    if normalized == "non_cso_flood_vol":
        return "Non-CSO Flood Volume [m3]"
    if normalized == "delta_non_cso_flood_vol":
        return "Non-CSO Flood Volume Delta [m3]"
    return value_column


def _default_plot_title_for_column(value_column: str) -> str:
    normalized = str(value_column).strip().lower()
    if normalized in {"total_flood_vol", "delta_total_flood_vol"}:
        return "Cumulative Total Flood Volume"
    if normalized in {"cso_flood_vol", "delta_cso_flood_vol"}:
        return "Cumulative Combined Sewer Overflow"
    if normalized in {"non_cso_flood_vol", "delta_non_cso_flood_vol"}:
        return "Cumulative Non-CSO Flood Volume"
    return value_column


def _slug(value: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in value).strip("_").lower()


def _format_sequence(value: Any) -> str:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return " x ".join(str(item) for item in value)
    return str(value)


def _truncate_value(value: str, *, max_len: int) -> str:
    compact = " ".join(str(value).split())
    if len(compact) <= max_len:
        return compact
    return compact[: max_len - 3] + "..."


_REPORT_BLOCKS: dict[str, Callable[[ReportContext, Mapping[str, Any]], None]] = {
    "run_summary": _render_run_summary,
    "reward_summary": _render_reward_summary,
    "metric_trajectory": _render_metric_trajectory,
    "checkpoint_ranking": _render_checkpoint_ranking,
    "precip_event_map": _render_precip_event_map,
    "eval_event_overview": _render_eval_event_overview,
    "eval_event_comparisons": _render_eval_event_comparisons,
    "event_metrics_overview": _render_event_metrics_overview,
    "event_comparison": _render_event_comparison,
}


__all__ = [
    "ReportBlockSpec",
    "ReportContext",
    "build_run_report",
    "build_run_report_from_spec",
    "write_run_manifest",
]
