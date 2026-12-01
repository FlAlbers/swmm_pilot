"""Shared non-GUI viewer helpers used by the Web UI and video rendering."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime
from typing import Iterable, List, Optional, Sequence, Tuple

import matplotlib.dates as mdates
import numpy as np


DEFAULT_STARTUP_NODE_IDS = ("T1", "T2", "T3", "T4")
DEFAULT_STARTUP_LINK_IDS = ("V2", "V3", "V5", "V6")


@dataclass
class ViewerPayload:
    """Mode-specific data and labels shared by viewer consumers."""

    mode: str
    pollutant: Optional[str]
    node_map_tn: np.ndarray
    flood_map_tn: np.ndarray
    outfall_tk: np.ndarray
    total_t: np.ndarray
    node_tn: np.ndarray
    link_tm: np.ndarray | None
    link_map: np.ndarray | None
    map_label: str
    total_title: str
    total_ylabel: str
    node_title: str
    node_ylabel: str
    link_title: str
    link_ylabel: str


def output_ids(elements) -> List[str]:
    """Normalize output node/link collections to a plain ordered list of IDs."""
    if hasattr(elements, "keys"):
        return [str(name) for name in list(elements.keys())]
    return [str(name) for name in list(elements)]


def select_ids(
    candidates: Sequence[str], explicit: Optional[Iterable[str]], max_items: Optional[int]
) -> List[str]:
    """Resolve a plotted ID list from explicit IDs or a simple leading subset."""
    if explicit:
        return list(explicit)
    if max_items is None or max_items >= len(candidates):
        return list(candidates)
    return list(candidates[:max_items])


def parse_csv_time(value: str) -> datetime | None:
    """Parse one SWMM timestamp from the episode CSV."""
    if not value:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M:%S.%f"):
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue
    return None


def load_control_targets(csv_path: str) -> Tuple[List[str], np.ndarray, np.ndarray]:
    """Read control-target columns from the optional episode CSV."""
    with open(csv_path, "r", encoding="utf-8") as fp:
        reader = csv.DictReader(fp)
        fieldnames = reader.fieldnames or []
        control_target_cols = [c for c in fieldnames if c.startswith("control_target_")]
        decoded_action_cols = [c for c in fieldnames if c.startswith("decoded_action_")]
        action_cols = [c for c in fieldnames if c.startswith("action_")]
        actuator_cols = [c for c in fieldnames if c.startswith("actuator_")]
        cols = control_target_cols or decoded_action_cols or actuator_cols or action_cols
        rows = list(reader)
    if not cols:
        return [], np.zeros((0, 0), dtype=float), np.asarray([], dtype=float)
    labels = []
    for col in cols:
        if col.startswith("action_"):
            labels.append(col.replace("action_", "control_target_", 1))
        elif col.startswith("decoded_action_"):
            labels.append(col.replace("decoded_action_", "control_target_", 1))
        elif col.startswith("actuator_"):
            labels.append(col.replace("actuator_", "control_target_", 1))
        else:
            labels.append(col)
    data = [[float(row.get(col, 0.0) or 0.0) for col in cols] for row in rows]
    time_values = [
        parsed
        for parsed in (parse_csv_time(str(row.get("swmm_time", "") or "")) for row in rows)
        if parsed is not None
    ]
    time_nums = (
        mdates.date2num(time_values)
        if len(time_values) == len(rows)
        else np.asarray([], dtype=float)
    )
    return labels, np.asarray(data, dtype=float), np.asarray(time_nums, dtype=float)


def compute_link_widths(
    flow_values: np.ndarray, *, max_flow: float | None = None, base: float = 0.8, scale: float = 3.2
) -> np.ndarray:
    """Scale absolute link values into visible network-line widths."""
    if flow_values.size == 0:
        return np.asarray([], dtype=float)
    if max_flow is None:
        max_flow = float(np.max(np.abs(flow_values)))
    if max_flow <= 0:
        return np.full_like(flow_values, base, dtype=float)
    return base + scale * (np.abs(flow_values) / max_flow)


def clip_xy(x_values, y_values) -> tuple[np.ndarray, np.ndarray]:
    """Flatten and clip x/y arrays to the same length before plotting."""
    x_arr = np.asarray(x_values).reshape(-1)
    y_arr = np.asarray(y_values).reshape(-1)
    n = min(len(x_arr), len(y_arr))
    return x_arr[:n], y_arr[:n]


def control_target_link_id(label: str) -> str:
    """Extract the underlying link ID from a control-target/action CSV column label."""
    if label.startswith("control_target_"):
        parts = label.split("_", 3)
        return parts[3] if len(parts) >= 4 else parts[-1]
    parts = label.split("_", 2)
    return parts[2] if len(parts) >= 3 else parts[-1]

