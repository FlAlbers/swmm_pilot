"""Select a retained checkpoint using validation CSO, never test-set results."""

import argparse
import json
import math
from pathlib import Path
import pickle
import re

import pandas as pd

from .episode_window import completed_step_durations

SELECTION_FILENAME = "paper_checkpoint_selection.json"


def validation_history(root: Path, metric: str) -> pd.DataFrame:
    """Read Tune's full result stream; CSV headers may predate the first validation."""
    path = root / "result.json"
    if path.is_file():
        rows = []
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                result = json.loads(line)
                if metric in result:
                    rows.append((result["training_iteration"], result[metric]))
        return pd.DataFrame(rows, columns=["training_iteration", metric])
    return pd.read_csv(root / "progress.csv")


def verify_validation_artifacts(root: Path, iteration: int) -> dict[str, Path]:
    """Return one complete episode log per validation event for the iteration."""
    events = json.loads((root / "scenario/eval_events.json").read_text())["events"]
    interval = int(json.loads((root / "run_manifest.json").read_text())["env_config"]["control_interval_sec"])
    expected = {event["event_id"]: event for event in events}
    if len(expected) != len(events):
        raise ValueError("Repeated expected validation event IDs.")
    files = sorted((root / "artifacts/eval").glob(f"iter{iteration:04d}_w*_env*_*.csv"))
    matched = {}
    for path in files:
        match = re.fullmatch(r"iter\d+_w\d+_env\d+_(.+)\.csv", path.name)
        event_id = match.group(1) if match else None
        if event_id not in expected or event_id in matched:
            raise ValueError(f"Unknown or repeated validation event: {path.name}")
        frame = pd.read_csv(path, usecols=["swmm_time", "terminated", "truncated"])
        try:
            completed_step_durations(frame, expected[event_id], interval)
        except ValueError as exc:
            raise ValueError(f"Incomplete validation episode {path.name}: {exc}") from exc
        matched[event_id] = path
    if not expected or set(matched) != set(expected):
        raise ValueError(f"Incomplete validation at iteration {iteration}: {len(matched)} / {len(expected)} events.")
    return matched


def select_checkpoint(root: Path, *, iteration: int | None = None) -> dict:
    """Select and record a checkpoint from a trusted training run."""
    root = root.resolve()
    metric = "val/metric/cso_volume"
    progress = validation_history(root, metric)
    if metric not in progress:
        raise ValueError(f"Missing validation metric {metric}.")
    values = pd.to_numeric(progress[metric], errors="coerce")
    valid = progress[values.map(lambda value: pd.notna(value) and math.isfinite(value))].copy()
    valid[metric] = values.loc[valid.index]
    if iteration is not None:
        valid = valid[valid["training_iteration"] == iteration]
    if valid.empty:
        raise ValueError("No finite validation result is available for the requested selection.")
    row = valid.sort_values([metric, "training_iteration"]).iloc[0]
    selected_iteration = int(row["training_iteration"])
    verify_validation_artifacts(root, selected_iteration)
    matches = []
    for state_path in sorted(root.glob("checkpoint_*/algorithm_state.pkl")):
        with state_path.open("rb") as stream:
            state = pickle.load(stream)
        if state.get("training_iteration") == selected_iteration:
            matches.append(state_path.parent)
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one retained checkpoint for iteration {selected_iteration}, found {len(matches)}.")
    selection = {
        "checkpoint": str(matches[0]), "iteration": selected_iteration,
        "selection_split": "validation", "metric": metric, "value": float(row[metric]),
        "rule": "explicit validation iteration" if iteration is not None else "minimum validation CSO, earliest iteration on ties",
        "test_results_used": False,
    }
    destination = root / SELECTION_FILENAME
    destination.write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    return selection


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--iteration", type=int, help="Choose a specific iteration with completed validation and a retained checkpoint.")
    args = parser.parse_args()
    try:
        selection = select_checkpoint(args.run_root, iteration=args.iteration)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(selection, indent=2))


if __name__ == "__main__":
    main()
