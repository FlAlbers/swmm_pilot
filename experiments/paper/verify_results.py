"""Recalculate manuscript totals from archived per-event results, without training."""

import csv
import json
import math
from pathlib import Path


REFERENCE = Path(__file__).with_name("reference")
CONTROLLERS = ("PPO", "SAC", "EFD", "Fixed", "Uncontrolled")


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check_membership(actual: list[str], expected: list[str], label: str) -> None:
    if not expected or len(set(expected)) != len(expected) or sorted(actual) != sorted(expected):
        raise ValueError(f"{label}: missing, unexpected, or duplicate identifiers.")


def checked_total(values: list[float], reported: float, label: str) -> float:
    if not all(math.isfinite(value) and value >= 0 for value in values):
        raise ValueError(f"{label}: invalid event volume.")
    total = math.fsum(values)
    if not math.isclose(total, reported, rel_tol=0, abs_tol=1e-6):
        raise ValueError(f"{label}: event sum {total} differs from archived total {reported}.")
    return total


def verify_results(reference: Path = REFERENCE) -> list[str]:
    """Check each event once and return totals only after all checks pass."""
    lines = []
    splits = json.loads((reference / "astlingen_events.json").read_text(encoding="utf-8"))["splits"]
    for split in ("validation", "test"):
        events = csv_rows(reference / f"{split}_event_cso.csv")
        summaries = csv_rows(reference / f"{split}_controller_summary.csv")
        check_membership([row["event_id"] for row in events], splits[split], f"Astlingen {split}")
        check_membership([row["controller"] for row in summaries], list(CONTROLLERS), f"{split} controllers")
        lines.append(f"Astlingen {split} ({len(events)} events): reported total CSO volume")
        reported = {row["controller"]: float(row[f"{split}_cso_m3"]) for row in summaries}
        for controller in CONTROLLERS:
            values = [float(row[f"{controller}_cso_m3"]) for row in events]
            total = checked_total(values, reported[controller], f"{split} {controller}")
            lines.append(f"  {controller}: {total:,.2f} m³")

    splits = json.loads((reference / "bellinge_events.json").read_text(encoding="utf-8"))["splits"]
    baseline = json.loads((reference / "bellinge_native_rules_reference.json").read_text(encoding="utf-8"))
    events = baseline["events"]
    check_membership([row["event_id"] for row in events], splits["validation"], "Bellinge validation")
    lines.append(f"Bellinge validation ({len(events)} events): native-rule baseline")
    for metric, label in (("cso_volume", "Local CSO"), ("pumpback_volume", "Pumpback"), ("flood_volume", "Flooding")):
        total = checked_total([row[metric] for row in events], baseline["totals"][metric], label)
        lines.append(f"  {label}: {total:,.2f} m³")
    return lines


if __name__ == "__main__":
    print("\n".join(verify_results()))
