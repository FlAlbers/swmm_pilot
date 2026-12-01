"""Episode logging helpers for step-level and summary logging."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Optional


DEFAULT_STEP_FIELDS = (
    "step",
    "swmm_time",
    "reward",
    "terminated",
    "truncated",
    "raw_action",
    "decoded_action",
)


@dataclass
class EpisodeLogger:
    """Write one episode step log and one episode summary row."""

    step_log_path: str
    summary_log_path: str
    extra_step_fields: Iterable[str] = field(default_factory=list)
    obs_labels: Iterable[str] | None = None
    sum_fields: Iterable[str] = field(default_factory=list)
    max_fields: Iterable[str] = field(default_factory=list)
    last_fields: Iterable[str] = field(default_factory=list)
    summary_meta: Optional[Dict[str, Any]] = None

    _step_fp: Optional[object] = field(init=False, default=None)
    _step_writer: Optional[csv.DictWriter] = field(init=False, default=None)
    _episode_reward: float = field(init=False, default=0.0)
    _episode_steps: int = field(init=False, default=0)
    _default_max_fields: Dict[str, Optional[float]] = field(init=False, default_factory=dict)
    _summary_sums: Dict[str, float] = field(init=False, default_factory=dict)
    _summary_max: Dict[str, float] = field(init=False, default_factory=dict)
    _summary_last: Dict[str, Any] = field(init=False, default_factory=dict)
    _summary_meta: Dict[str, Any] = field(init=False, default_factory=dict)
    _step_fieldnames: list[str] = field(init=False, default_factory=list)
    _summary_fieldnames: list[str] = field(init=False, default_factory=list)
    _started: bool = field(init=False, default=False)
    _finalized: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        """Normalize configurable field collections to stable tuples."""
        self.extra_step_fields = tuple(dict.fromkeys(self.extra_step_fields))
        self.obs_labels = tuple(self.obs_labels) if self.obs_labels is not None else None
        self.sum_fields = tuple(dict.fromkeys(self.sum_fields))
        self.max_fields = tuple(dict.fromkeys(self.max_fields))
        self.last_fields = tuple(dict.fromkeys(self.last_fields))
        self.summary_meta = dict(self.summary_meta or {})

    def _build_step_fieldnames(self) -> list[str]:
        """Build the CSV header for the step log."""
        fieldnames = list(DEFAULT_STEP_FIELDS)
        if self.obs_labels:
            fieldnames.extend([f"obs_{label}" for label in self.obs_labels])
        else:
            fieldnames.append("obs")
        fieldnames.extend(self.extra_step_fields)
        return fieldnames

    def _build_summary_fieldnames(self) -> list[str]:
        """Build the CSV header for the summary log."""
        fieldnames = ["episode_steps", "episode_reward"]
        fieldnames.extend(self.sum_fields)
        fieldnames.extend(self.max_fields)
        fieldnames.extend(self.last_fields)
        fieldnames.extend(self.summary_meta.keys())
        return list(dict.fromkeys(fieldnames))

    def start(self) -> None:
        """Open the step log file and write the header."""
        if self._started or self._finalized:
            raise RuntimeError("EpisodeLogger is single-use. Create a new logger per episode.")
        Path(self.step_log_path).parent.mkdir(parents=True, exist_ok=True)
        self._step_fp = open(self.step_log_path, "w", newline="", encoding="utf-8")
        fieldnames = self._build_step_fieldnames()
        self._step_fieldnames = list(fieldnames)
        self._step_writer = csv.DictWriter(self._step_fp, fieldnames=fieldnames)
        self._step_writer.writeheader()
        self._episode_reward = 0.0
        self._episode_steps = 0
        self._summary_sums = {field: 0.0 for field in self.sum_fields}
        self._summary_max = {}
        self._summary_last = {field: None for field in self.last_fields}
        self._summary_meta = dict(self.summary_meta or {})
        self._summary_fieldnames = self._build_summary_fieldnames()
        self._started = True

    def set_summary_meta(self, meta: Dict[str, Any]) -> None:
        """Attach summary metadata (event id, seed, config hash, etc.)."""
        if self._finalized:
            raise RuntimeError("Cannot update summary metadata after finalize().")
        if not self._started:
            self.summary_meta.update(meta)
            return
        self._summary_meta.update(meta)
        for key in meta:
            if key not in self._summary_fieldnames:
                self._summary_fieldnames.append(key)

    def _update_custom_summary_fields(self, extra: Dict[str, Any]) -> None:
        """Apply sum/max/last reducers to configured extra fields."""
        for field in self.sum_fields:
            value = extra.get(field)
            if value is not None:
                self._summary_sums[field] = self._summary_sums.get(field, 0.0) + float(value)
        for field in self.max_fields:
            value = extra.get(field)
            if value is not None:
                current = self._summary_max.get(field, float("-inf"))
                self._summary_max[field] = max(current, float(value))
        for field in self.last_fields:
            if field in extra:
                self._summary_last[field] = extra[field]

    def _build_summary_row(self) -> Dict[str, Any]:
        """Build the final summary row for one episode."""
        summary_row = {
            "episode_steps": self._episode_steps,
            "episode_reward": self._episode_reward,
        }
        summary_row.update(self._summary_sums)
        summary_row.update(self._summary_max)
        summary_row.update(self._summary_last)
        summary_row.update(self._summary_meta)
        return summary_row

    def log_step(
        self,
        step: int,
        swmm_time: Any,
        raw_action: Any,
        decoded_action: Any,
        obs: Any,
        reward: float,
        terminated: bool,
        truncated: bool,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Append a step row and update summary stats."""
        if not self._started or self._step_writer is None:
            raise RuntimeError("Call start() before log_step().")
        if self._finalized:
            raise RuntimeError("Cannot log steps after finalize().")

        row = {
            "step": step,
            "swmm_time": swmm_time,
            "reward": reward,
            "terminated": terminated,
            "truncated": truncated,
            "raw_action": raw_action,
            "decoded_action": decoded_action,
        }
        if self.obs_labels:
            for label, value in zip(self.obs_labels, obs):
                row[f"obs_{label}"] = value
        else:
            row["obs"] = obs
        if extra:
            for key, value in extra.items():
                if key in self._step_fieldnames:
                    row[key] = value
        self._step_writer.writerow(row)
        self._step_fp.flush()

        self._episode_reward += reward
        self._episode_steps = step + 1

        if extra:
            self._update_custom_summary_fields(extra)

    def finalize(self) -> None:
        """Write one summary row and close files."""
        if self._finalized:
            return
        if not self._started:
            raise RuntimeError("Call start() before finalize().")
        summary_row = self._build_summary_row()
        Path(self.summary_log_path).parent.mkdir(parents=True, exist_ok=True)
        with open(self.summary_log_path, "a", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=self._summary_fieldnames)
            if fp.tell() == 0:
                writer.writeheader()
            writer.writerow({field: summary_row.get(field) for field in self._summary_fieldnames})

        if self._step_fp is not None:
            self._step_fp.close()
            self._step_fp = None
            self._step_writer = None
        self._finalized = True

    def close(self) -> None:
        """Finalize the current episode log."""
        if not self._started or self._finalized:
            return
        self.finalize()
