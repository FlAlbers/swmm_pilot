"""Compare completed controller evaluations on exactly the same event set."""

import argparse
import csv
from html import escape
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
import pandas as pd


def comparison_table(runs: dict[str, Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fail rather than compare missing, repeated, or mismatched events."""
    return _comparison_table(_read_comparison_inputs(runs))


def _read_bellinge_validation(root: Path, selection_path: Path) -> tuple[pd.DataFrame, dict]:
    """Reconstruct per-event volumes from the selected training validation logs."""
    from .configuration import load_preset, load_split
    from .execution import summarize_steps
    from .select_checkpoint import verify_validation_artifacts

    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    manifest = json.loads((root / "run_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("metadata", {}).get("paper_preset") != "bellinge_ppo":
        raise ValueError("Comparison of training validation logs is supported for the Bellinge paper preset.")
    if selection["selection_split"] != "validation":
        raise ValueError("The Bellinge checkpoint must be selected on validation.")
    preset = load_preset("bellinge_ppo")
    frozen = load_split("bellinge_ppo")
    events = frozen["splits"]["validation"]
    episode_logs = verify_validation_artifacts(root, int(selection["iteration"]))
    if set(episode_logs) != set(events):
        raise ValueError("Training validation logs do not match the frozen Bellinge validation events.")
    required_columns = {f"log_{source}" for metric in preset["metric_specs"] for source in metric["signal"]["sources"]}
    rows = []
    for event_id in events:
        frame = pd.read_csv(episode_logs[event_id])
        if not required_columns.issubset(frame.columns):
            raise ValueError(
                f"{episode_logs[event_id]} lacks the metric signals needed for comparison. "
                "For an older trial, replay its checkpoint with evaluate --split validation "
                "and pass the replay output via --run."
            )
        metrics = summarize_steps(
            frame, frozen["events"][event_id], preset["metric_specs"],
            control_interval_sec=preset["control_interval_sec"],
        )
        rows.append({"event_id": event_id, **metrics})
    return pd.DataFrame(rows), {
        "event_ids": events, "split": "validation", "checkpoint": selection["checkpoint"],
    }


def _read_comparison_inputs(runs: dict[str, Path]) -> dict[str, tuple[pd.DataFrame, dict]]:
    from .select_checkpoint import SELECTION_FILENAME

    inputs = {}
    for label, root in runs.items():
        selection_path = root / SELECTION_FILENAME
        try:
            if selection_path.is_file():
                inputs[label] = _read_bellinge_validation(root, selection_path)
            else:
                inputs[label] = (
                    pd.read_csv(root / "aggregate/paper_event_metrics.csv"),
                    _read_standalone_provenance(root),
                )
        except (OSError, ValueError, KeyError) as exc:
            raise ValueError(f"{label} ({root}): {exc}") from exc
    return inputs


def _read_standalone_provenance(root: Path) -> dict:
    provenance = json.loads((root / "paper_provenance.json").read_text(encoding="utf-8"))
    if "event_ids" not in provenance:
        manifest_path = root / "run_manifest.json"
        if not manifest_path.is_file():
            raise ValueError("paper_provenance.json is missing event_ids and run_manifest.json is absent.")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if "selected_event_ids" not in manifest:
            raise ValueError("Neither paper_provenance.json nor run_manifest.json identifies the selected events.")
        provenance = {**manifest.get("metadata", {}), **provenance, "event_ids": manifest["selected_event_ids"]}
        policy = manifest.get("backend_config", {}).get("policy")
        if isinstance(policy, dict) and "checkpoint" in policy:
            provenance.setdefault("checkpoint", policy["checkpoint"])
    event_ids = provenance["event_ids"]
    if not isinstance(event_ids, list) or not event_ids or not all(isinstance(event_id, str) for event_id in event_ids):
        raise ValueError("The recorded event IDs must be a nonempty list of event identifiers.")
    return provenance


def _comparison_table(inputs: dict[str, tuple[pd.DataFrame, dict]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    events = None
    expected_ids = None
    summaries = []
    for label, (frame, provenance) in inputs.items():
        if frame.empty or frame["event_id"].duplicated().any():
            raise ValueError(f"Empty or repeated events for {label}")
        event_ids = set(frame["event_id"])
        if event_ids != set(provenance["event_ids"]):
            raise ValueError(f"Missing or unexpected frozen events for {label}")
        if expected_ids is not None and event_ids != expected_ids:
            raise ValueError(f"Event-set mismatch for {label}")
        expected_ids = event_ids
        values = pd.to_numeric(frame["cso_volume"], errors="raise")
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite CSO values for {label}")
        summaries.append({"controller": label, "cso_volume_m3": values.sum(), "setting_changes": frame["setting_changes"].sum()})
        column = frame[["event_id"]].assign(**{label: values})
        events = column if events is None else events.merge(column, on="event_id", validate="one_to_one")
    return events, _with_efd_difference(pd.DataFrame(summaries))


def _with_efd_difference(summary: pd.DataFrame) -> pd.DataFrame:
    if "EFD" in summary["controller"].values:
        baseline = summary.loc[summary["controller"] == "EFD", "cso_volume_m3"].iloc[0]
        summary["difference_vs_EFD_m3"] = summary["cso_volume_m3"] - baseline
        summary["difference_vs_EFD_pct"] = 100 * summary["difference_vs_EFD_m3"] / baseline if baseline else np.nan
    return summary


def _save_figure(figure: Figure, output: Path, name: str) -> None:
    figure.tight_layout()
    for suffix in ("png", "pdf", "svg"):
        figure.savefig(output / f"{name}.{suffix}", dpi=600, bbox_inches="tight")
    plt.close(figure)


def _validation_curve(trial: Path, metric: str) -> list[dict]:
    """Accumulate training steps before taking the rows with validation results."""
    result = trial / "result.json"
    path = result if result.is_file() else trial / "progress.csv"
    curve = []
    sampled = 0
    counts_complete = True
    with path.open(encoding="utf-8-sig", newline="") as stream:
        records = (json.loads(line) for line in stream if line.strip()) if path == result else csv.DictReader(stream)
        for expected_iteration, record in enumerate(records, start=1):
            iteration = int(record["training_iteration"])
            steps = pd.to_numeric(record.get("env_runners/num_env_steps_sampled"), errors="coerce")
            counts_complete = counts_complete and iteration == expected_iteration and np.isfinite(steps) and steps >= 0
            if counts_complete:
                sampled += int(steps)
            volume = pd.to_numeric(record.get(metric), errors="coerce")
            if np.isfinite(volume):
                curve.append({
                    "iteration": iteration, "sampled_control_steps": sampled if counts_complete else None,
                    "cso_volume_m3": volume,
                })
    return curve


def _checkpoint_validation(checkpoint: Path, expected_ids: set[str]) -> tuple[dict, list[dict]]:
    from .select_checkpoint import SELECTION_FILENAME

    trial = checkpoint.parent
    selection_path = trial / SELECTION_FILENAME
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if (
        Path(selection["checkpoint"]).resolve() != checkpoint.resolve()
        or selection["selection_split"] != "validation"
        or selection["test_results_used"] is not False
        or selection["metric"] != "val/metric/cso_volume"
    ):
        raise ValueError("saved validation selection does not match the tested checkpoint")
    events = json.loads((trial / "scenario/eval_events.json").read_text(encoding="utf-8"))["events"]
    if len(events) != len(expected_ids) or {event["event_id"] for event in events} != expected_ids:
        raise ValueError("training validation events do not match the frozen validation split")
    iteration, volume = int(selection["iteration"]), float(selection["value"])
    if not np.isfinite(volume):
        raise ValueError("saved validation CSO is not finite")
    try:
        curve = _validation_curve(trial, selection["metric"])
    except FileNotFoundError:
        curve = []
    selected = [row for row in curve if row["iteration"] == iteration]
    if selected and (len(selected) != 1 or not np.isclose(selected[0]["cso_volume_m3"], volume, atol=1e-6, rtol=0)):
        raise ValueError("saved validation CSO does not match the training history")
    return {
        "iteration": iteration,
        "sampled_control_steps": selected[0]["sampled_control_steps"] if selected else None,
        "cso_volume_m3": volume, "source": str(selection_path),
    }, curve


def _validation_section(runs: dict[str, Path], inputs: dict, output: Path) -> list[str]:
    from .configuration import load_split
    from .figures import COLORS

    expected_ids = set(load_split("astlingen_ppo")["splits"]["validation"])
    summaries, histories, notes = [], [], []
    for label, root in runs.items():
        record = inputs[label][1]
        mode = record.get("control_mode")
        try:
            if mode == "checkpoint":
                summary, curve = _checkpoint_validation(Path(record["checkpoint"]), expected_ids)
                histories.extend(
                    {"controller": label, **row, "selected": row["iteration"] == summary["iteration"]}
                    for row in curve
                )
                if summary["sampled_control_steps"] is None:
                    notes.append(f"{label}: sampled control steps at selection are unavailable.")
            elif mode in {"efd", "fixed", "uncontrolled"}:
                baseline = root.with_name(f"{root.name}_validation")
                frame, provenance = _read_comparison_inputs({label: baseline})[label]
                if (
                    provenance["split"] != "validation"
                    or provenance.get("control_mode") != mode
                    or set(provenance["event_ids"]) != expected_ids
                ):
                    raise ValueError("baseline does not match the frozen validation split or control mode")
                _, totals = _comparison_table({label: (frame, provenance)})
                summary = {"cso_volume_m3": totals.iloc[0]["cso_volume_m3"], "source": str(baseline)}
            else:
                continue
        except FileNotFoundError:
            notes.append(f"{label}: saved validation results are unavailable.")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            notes.append(f"{label}: validation unavailable ({exc}).")
        else:
            summaries.append({"controller": label, "iteration": None, "sampled_control_steps": None, **summary})

    section = [
        "<h2>Validation — checkpoint selection</h2>",
        f"<p>{len(expected_ids)} events. Validation is used to select checkpoints; "
        "the held-out events below are not used for selection.</p>",
    ]
    if not any(row["controller"] == "EFD" for row in summaries):
        section.append("<p>No EFD result on the validation split is available for comparison.</p>")
    if histories:
        history = pd.DataFrame(histories)
        history.to_csv(output / "validation_trajectory.csv", index=False)
        plotted = history.dropna(subset=["sampled_control_steps"])
        if not plotted.empty:
            figure, axis = plt.subplots(figsize=(7.2, 4.2))
            for label, group in plotted.groupby("controller", sort=False):
                (line,) = axis.plot(
                    group["sampled_control_steps"] / 1000, group["cso_volume_m3"],
                    "o-", ms=3, color=COLORS.get(label), label=label,
                )
                selected = group[group["selected"]]
                axis.scatter(selected["sampled_control_steps"] / 1000, selected["cso_volume_m3"],
                             color=line.get_color(), edgecolor="black", zorder=5)
            for row in summaries:
                if row["iteration"] is None:
                    axis.axhline(row["cso_volume_m3"], ls="--", color=COLORS.get(row["controller"]), label=row["controller"])
            axis.set(xlabel="Sampled control steps (×10³)", ylabel="Total CSO volume [m³]")
            axis.grid(alpha=.25)
            axis.legend()
            _save_figure(figure, output, "validation_trajectory")
            section.extend([
                '<img src="validation_trajectory.svg" alt="Validation CSO by sampled control steps">',
                "<p>Outlined markers show the checkpoints used for the held-out test.</p>",
            ])
        section.append('<p><a href="validation_trajectory.csv">Download validation history</a></p>')
    if summaries:
        totals = _with_efd_difference(pd.DataFrame(summaries))
        for column in ("iteration", "sampled_control_steps"):
            totals[column] = totals[column].astype("Int64")
        totals.to_csv(output / "validation_summary.csv", index=False)
        section.extend([
            totals.rename(columns={
                "controller": "Controller", "iteration": "Selected iteration",
                "sampled_control_steps": "Sampled control steps",
                "cso_volume_m3": "Total CSO volume [m³]", "source": "Source",
                "difference_vs_EFD_m3": "Difference from EFD [m³]", "difference_vs_EFD_pct": "Difference from EFD [%]",
            }).to_html(index=False, float_format="{:,.2f}".format, na_rep="—"),
            '<a href="validation_summary.csv">Download validation summary</a>',
        ])
    section.extend(f"<p>{escape(note)}</p>" for note in notes)
    return section


def _action_penalty_rows(summary: pd.DataFrame, inputs: dict) -> pd.DataFrame:
    variants = {"astlingen_ppo": "PPO", "astlingen_sac": "SAC"}
    rows = []
    for entry in summary.to_dict("records"):
        label = entry["controller"]
        record = inputs[label][1]
        algorithm = variants.get(record.get("paper_preset"))
        weight = pd.to_numeric(record.get("action_penalty"), errors="coerce")
        if (
            record.get("control_mode") != "checkpoint"
            or algorithm is None
            or not np.isfinite(weight)
            or weight < 0
        ):
            raise ValueError(f"{label}: action-penalty plots require an Astlingen policy evaluation with a recorded weight.")
        rows.append({
            "controller": label, "algorithm": algorithm, "action_penalty_weight": weight,
            "validation_cso_m3": entry["cso_volume_m3"], "setting_changes": entry["setting_changes"],
        })
    sweep = pd.DataFrame(rows)
    if sweep.duplicated(subset=["algorithm", "action_penalty_weight"]).any():
        raise ValueError("Action-penalty plots require at most one run per algorithm and weight.")
    return sweep


def _plot_event_comparison(events: pd.DataFrame, output: Path) -> None:
    from .figures import COLORS

    ordered = events.sort_values("EFD", ascending=False) if "EFD" in events else events
    volumes = ordered.set_index("event_id")
    volumes.index = volumes.index.str.removeprefix("astlingen_")
    axis = volumes.plot.bar(figsize=(11.5, 4.8), width=.8, color={
        label: COLORS.get(label, f"C{index % 10}") for index, label in enumerate(volumes.columns)
    })
    axis.set(xlabel="Event", ylabel="CSO volume [m³]")
    axis.tick_params(axis="x", labelrotation=65, labelsize=8)
    for tick in axis.get_xticklabels():
        tick.set_horizontalalignment("right")
    axis.grid(axis="y", alpha=.25)
    _save_figure(axis.figure, output, "event_comparison")


def build_comparison_report(runs: dict[str, Path], output: Path, *, action_penalty_plot: bool = False) -> Path:
    """Report measurements from the supplied evaluations, without loading policies or reference tables."""
    inputs = _read_comparison_inputs(runs)
    events, summary = _comparison_table(inputs)
    sources = []
    splits = set()
    for label, (_, record) in inputs.items():
        splits.add(record["split"])
        sources.append({"Controller": label, "Source directory": str(runs[label]),
                        "Checkpoint or baseline": record.get("checkpoint") or record["control_mode"]})
    if len(splits) != 1:
        raise ValueError("Cannot compare evaluations from different splits.")
    split = splits.pop()
    if action_penalty_plot and split != "validation":
        raise ValueError("Action-penalty plots require validation results.")
    sweep = _action_penalty_rows(summary, inputs) if action_penalty_plot else None
    output.mkdir(parents=True, exist_ok=True)
    events.to_csv(output / "event_comparison.csv", index=False)
    summary.to_csv(output / "controller_summary.csv", index=False)
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.bar(summary["controller"], summary["cso_volume_m3"])
    axis.set_ylabel("Total CSO volume [m³]")
    axis.grid(axis="y", alpha=0.25)
    _save_figure(figure, output, "controller_comparison")
    _plot_event_comparison(events, output)
    penalty_section = []
    if sweep is not None:
        from .figures import action_penalty

        _save_figure(action_penalty(sweep), output, "action_penalty")
        sweep.to_csv(output / "action_penalty_summary.csv", index=False)
        penalty_section = [
            "<h2>Action-penalty trade-off</h2>",
            '<img src="action_penalty.svg" alt="Validation CSO versus actuator setting changes">',
            '<p><a href="action_penalty_summary.csv">Download action-penalty results</a></p>',
        ]
    totals = summary.rename(columns={
        "controller": "Controller", "cso_volume_m3": "Total CSO volume [m³]",
        "setting_changes": "Actuator setting changes",
        "difference_vs_EFD_m3": "Difference from EFD [m³]", "difference_vs_EFD_pct": "Difference from EFD [%]",
    })
    destination = output / "index.html"
    destination.write_text("\n".join([
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Controller comparison</title>',
        '<style>body{font:16px system-ui;max-width:70em;margin:2em auto;padding:0 1em}'
        'td,th{padding:.35em .65em}table{border-collapse:collapse}tr{border-bottom:1px solid #ccc}'
        'td{overflow-wrap:anywhere}img{max-width:100%}</style><h1>Controller comparison</h1>',
        *(_validation_section(runs, inputs, output) if split == "test" else []),
        "<h2>Held-out test</h2>" if split == "test" else "<h2>Validation</h2>",
        f'<p>Split: {escape(split)} · {len(events)} events · {len(runs)} controllers.</p>',
        '<h2>Hydraulic performance</h2><img src="controller_comparison.svg" alt="Total CSO volume by controller">',
        totals.to_html(index=False, float_format="{:,.2f}".format, na_rep="—"),
        '<a href="controller_summary.csv">Download controller summary</a>',
        *penalty_section,
        '<h2>CSO volume per event [m³]</h2>',
        '<img src="event_comparison.svg" alt="CSO volume per event by controller">',
        events.rename(columns={"event_id": "Event"}).to_html(index=False, float_format="{:,.2f}".format),
        '<a href="event_comparison.csv">Download per-event results</a>',
        '<h2>Evaluations used</h2>', pd.DataFrame(sources).to_html(index=False), '</html>',
    ]), encoding="utf-8")
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--run", action="append", metavar="ALIAS=RUN_ROOT", help="Use explicit input directories.")
    source.add_argument("--scenario", choices=("astlingen", "bellinge"), default="astlingen", help="Use the guide's default run IDs for this scenario.")
    parser.add_argument("--output", type=Path, help="Override the report directory.")
    parser.add_argument("--action-penalty-plot", action="store_true", help="Plot the trade-off for Astlingen validation runs.")
    args = parser.parse_args()
    runs = {}
    if args.run:
        if args.output is None:
            parser.error("Specify --output for a custom comparison.")
        for value in args.run:
            label, separator, path = value.partition("=")
            if not separator or not path or not label or label in runs:
                parser.error("Use unique aliases in --run ALIAS=RUN_ROOT.")
            runs[label] = Path(path).resolve()
    elif args.scenario == "astlingen":
        runs = {
            "PPO": Path("runs/Paper_test_astlingen_ppo"),
            "SAC": Path("runs/Paper_test_astlingen_sac"),
            "EFD": Path("runs/baselines/baseline_efd"),
            "Fixed": Path("runs/baselines/baseline_fixed"),
            "Uncontrolled": Path("runs/baselines/baseline_uncontrolled"),
        }
    try:
        output = args.output or Path("runs/comparison_test")
        if args.scenario == "bellinge":
            from .evaluate import DEFAULT_TRAINING_RUN_IDS, resolve_training_trial

            runs = {
                "PPO": resolve_training_trial(
                    "bellinge_ppo", Path.cwd(), DEFAULT_TRAINING_RUN_IDS["bellinge_ppo"], action_penalty=None,
                ),
                "Native": Path("runs/baselines/bellinge_native"),
            }
            output = args.output or Path("runs/comparison_bellinge")
        report = build_comparison_report(runs, output, action_penalty_plot=args.action_penalty_plot)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Could not build comparison from the supplied evaluations: {exc}\n")
    print(report.resolve())


if __name__ == "__main__":
    main()
