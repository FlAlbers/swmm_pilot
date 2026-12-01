"""Episode-level artifact and logging helpers for SwmmGym."""

from __future__ import annotations

from contextlib import suppress
import csv
import json
import logging
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import numpy as np


logger = logging.getLogger(__name__)

WINDOWS_SAFE_PATH_LIMIT = 240
LONGEST_EPISODE_ARTIFACT_SUFFIX = "_r.inp"
CURRENT_ITERATION_FILENAME = "_current_iteration.txt"
ACTIVE_EVALUATION_ITERATION_FILENAME = "_active_evaluation_iteration.txt"
EpisodeArtifactMode = Literal["none", "summary", "full"]
VALID_EPISODE_ARTIFACT_MODES = {"none", "summary", "full"}


def _fs_path(path: str) -> str:
    """Return a path suitable for local filesystem calls on Windows."""
    if os.name != "nt":
        return path
    path = os.path.abspath(path)
    if path.startswith("\\\\?\\"):
        return path
    if path.startswith("\\\\"):
        return "\\\\?\\UNC\\" + path[2:]
    return "\\\\?\\" + path


def _ensure_dir(path: str) -> None:
    os.makedirs(_fs_path(path), exist_ok=True)


def _ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        _ensure_dir(parent)


def _read_iteration_marker(log_dir: str | None, filename: str) -> int | None:
    """Return one integer marker value from the episode artifact directory."""
    if not log_dir:
        return None
    marker_path = os.path.join(log_dir, filename)
    try:
        with open(_fs_path(marker_path), "r", encoding="utf-8") as fp:
            raw_value = fp.read().strip()
    except OSError:
        return None
    if not raw_value:
        return None
    try:
        return int(raw_value)
    except ValueError:
        return None


def _read_iteration_prefix(log_dir: str | None) -> str:
    """Return the current training-iteration filename prefix, if configured."""
    iteration = _read_iteration_marker(log_dir, CURRENT_ITERATION_FILENAME)
    if iteration is None:
        return ""
    return f"iter{iteration:04d}_"


def _is_eval_logging_active(log_dir: str | None) -> bool:
    """Return whether eval artifact logging is enabled for the current iteration."""
    current_iteration = _read_iteration_marker(log_dir, CURRENT_ITERATION_FILENAME)
    active_evaluation_iteration = _read_iteration_marker(
        log_dir,
        ACTIVE_EVALUATION_ITERATION_FILENAME,
    )
    return (
        current_iteration is not None
        and active_evaluation_iteration is not None
        and current_iteration == active_evaluation_iteration
    )


def _raise_if_windows_path_too_long(path: str) -> None:
    """Fail early before Windows path-length errors surface in artifact writes."""
    if os.name != "nt":
        return
    absolute_path = os.path.abspath(path)
    if len(absolute_path) <= WINDOWS_SAFE_PATH_LIMIT:
        return
    raise OSError(
        "Episode artifact path is too long for reliable Windows handling "
        f"({len(absolute_path)} chars): {absolute_path}. Move output_root closer "
        "to the drive root or shorten experiment/run/event ids."
    )


def resolve_episode_artifact_mode(
    *,
    episode_artifact_mode: str,
) -> EpisodeArtifactMode:
    """Validate and return one canonical episode-artifact mode."""
    resolved_mode = str(episode_artifact_mode)
    if resolved_mode not in VALID_EPISODE_ARTIFACT_MODES:
        raise ValueError(
            "episode_artifact_mode must be 'none', 'summary', or 'full'."
        )
    return resolved_mode  # type: ignore[return-value]


def resolve_full_artifacts_every_n_episodes(
    *,
    episode_artifact_mode: EpisodeArtifactMode,
    full_artifacts_every_n_episodes: int | None,
) -> int | None:
    """Resolve optional full-artifact sampling cadence for summary mode only."""
    cadence = full_artifacts_every_n_episodes
    if cadence is not None:
        cadence = int(cadence)
        if cadence < 1:
            raise ValueError("full_artifacts_every_n_episodes must be >= 1.")
    if episode_artifact_mode != "summary":
        return None
    return cadence


@dataclass
class EpisodeLogState:
    """Per-episode logging resources and in-memory array buffers."""

    fp: object | None = None
    writer: csv.DictWriter | None = None
    base_path: str | None = None
    array_data: dict[str, list] = field(default_factory=dict)
    write_csv: bool = False
    write_arrays: bool = False


@dataclass
class EpisodeState:
    """Per-episode identifiers and artifact bookkeeping."""

    current_event_id: str | None = None
    forecast_path: str | None = None
    window_start: str | None = None
    window_end: str | None = None
    summary: dict | None = None
    patched_inp_path: str | None = None
    transient_artifact_paths: list[str] = field(default_factory=list)
    persistent_swmm_artifact_paths: dict[str, str] = field(default_factory=dict)


def progress_status_path(
    status_dir: str,
    *,
    worker_index: int,
    env_index: int,
) -> str:
    """Return the per-worker progress heartbeat file path."""
    return os.path.join(status_dir, f"w{worker_index}_env{env_index}.json")


def write_progress_status(status_path: str, payload: dict[str, Any]) -> None:
    """Publish a complete heartbeat or leave the previous snapshot in place."""
    temp_path = None
    try:
        _ensure_parent_dir(status_path)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=_fs_path(os.path.dirname(status_path) or "."),
            suffix=".tmp",
            delete=False,
        ) as stream:
            temp_path = stream.name
            json.dump(payload, stream, ensure_ascii=True, indent=2)
        os.replace(_fs_path(temp_path), _fs_path(status_path))
        temp_path = None
    except OSError:
        logger.debug("Could not publish progress heartbeat at %s", status_path, exc_info=True)
    finally:
        if temp_path is not None:
            with suppress(OSError):
                os.unlink(_fs_path(temp_path))


def open_step_log(
    log_state: EpisodeLogState,
    log_path: str,
    *,
    fieldnames: Sequence[str],
) -> None:
    """Open the per-step CSV log and write its header."""
    _ensure_parent_dir(log_path)
    log_state.fp = open(_fs_path(log_path), "w", newline="", encoding="utf-8")
    log_state.writer = csv.DictWriter(log_state.fp, fieldnames=list(fieldnames))
    log_state.writer.writeheader()


def configure_episode_logging(
    log_state: EpisodeLogState,
    *,
    log_dir: str | None,
    episode_artifact_mode: EpisodeArtifactMode,
    runtime_phase: str | None,
    full_artifacts_every_n_episodes: int | None,
    episode_count: int,
    worker_index: int,
    env_index: int,
    event_id: str | None,
    fieldnames: Sequence[str],
) -> None:
    """Decide whether to write CSV or array logs for the new episode."""
    log_state.write_csv = bool(log_dir) and episode_artifact_mode in {"summary", "full"}
    if episode_artifact_mode == "full":
        log_state.write_arrays = bool(log_dir)
    elif episode_artifact_mode == "summary":
        log_state.write_arrays = (
            bool(log_dir)
            and full_artifacts_every_n_episodes is not None
            and episode_count % int(full_artifacts_every_n_episodes) == 0
        )
    else:
        log_state.write_arrays = False

    if runtime_phase == "eval" and not _is_eval_logging_active(log_dir):
        log_state.write_csv = False
        log_state.write_arrays = False

    log_state.base_path = None
    if not log_dir or not (log_state.write_csv or log_state.write_arrays):
        return

    _ensure_dir(log_dir)
    event_tag = event_id or "none"
    iteration_prefix = _read_iteration_prefix(log_dir)
    log_path = os.path.join(
        log_dir,
        f"{iteration_prefix}w{worker_index}_env{env_index}_{event_tag}.csv",
    )
    if runtime_phase == "eval" and os.path.exists(_fs_path(log_path)):
        log_state.write_csv = False
        log_state.write_arrays = False
        return
    log_state.base_path = log_path[:-4]
    _raise_if_windows_path_too_long(
        f"{log_state.base_path}{LONGEST_EPISODE_ARTIFACT_SUFFIX}"
    )
    if log_state.write_csv:
        open_step_log(log_state, log_path, fieldnames=fieldnames)


def initialize_episode_artifacts(log_state: EpisodeLogState, inp_path: str) -> None:
    """Copy input artifacts needed for detailed episode logging."""
    if not log_state.write_arrays or not log_state.base_path:
        return
    inp_copy_path = f"{log_state.base_path}.inp"
    _ensure_parent_dir(inp_copy_path)
    try:
        shutil.copy2(_fs_path(inp_path), _fs_path(inp_copy_path))
    except Exception:
        pass


def bind_runtime_swmm_artifacts(
    episode_state: EpisodeState,
    log_state: EpisodeLogState,
) -> tuple[str, str]:
    """Prepare short runtime paths and optional persistent artifact targets."""
    episode_state.persistent_swmm_artifact_paths = {}
    reportfile = create_runtime_swmm_artifact_path(episode_state, ".rpt")
    outputfile = create_runtime_swmm_artifact_path(episode_state, ".out")
    if log_state.write_arrays and log_state.base_path:
        episode_state.persistent_swmm_artifact_paths.update(
            {
                reportfile: f"{log_state.base_path}.rpt",
                outputfile: f"{log_state.base_path}.out",
            }
        )
    return reportfile, outputfile


def create_runtime_swmm_artifact_path(
    episode_state: EpisodeState,
    suffix: str,
) -> str:
    """Create a short-lived SWMM output path for the native engine."""
    fd, path = tempfile.mkstemp(prefix="swmm_runtime_", suffix=suffix)
    os.close(fd)
    episode_state.transient_artifact_paths.append(path)
    return path


def initialize_array_log(log_state: EpisodeLogState) -> None:
    """Initialize optional per-step array logging buffers."""
    if log_state.write_arrays:
        log_state.array_data = {"features": []}
    else:
        log_state.array_data = {}


def append_array_snapshot(log_state: EpisodeLogState, obs_snapshot: np.ndarray) -> None:
    """Append one observation snapshot to the in-memory array log."""
    if not log_state.write_arrays or not log_state.array_data:
        return
    log_state.array_data["features"].append(obs_snapshot)


def write_array_log_bundle(
    log_state: EpisodeLogState,
    *,
    observation_labels: Sequence[str],
    actuator_ids: Sequence[str],
    control_target_labels: Sequence[str],
) -> None:
    """Persist accumulated array snapshots to a compressed NPZ file."""
    if not log_state.write_arrays or not log_state.base_path or not log_state.array_data:
        return
    npz_path = f"{log_state.base_path}.npz"
    _ensure_parent_dir(npz_path)
    np.savez_compressed(
        _fs_path(npz_path),
        observation_labels=np.asarray(observation_labels, dtype=object),
        actuator_ids=np.asarray(actuator_ids, dtype=object),
        control_target_labels=np.asarray(control_target_labels, dtype=object),
        features=np.asarray(log_state.array_data["features"], dtype=np.float32),
    )


def close_log_files(
    log_state: EpisodeLogState,
    *,
    observation_labels: Sequence[str],
    actuator_ids: Sequence[str],
    control_target_labels: Sequence[str],
) -> None:
    """Close open log files and persist any deferred array outputs."""
    if log_state.fp is not None:
        try:
            log_state.fp.close()
        finally:
            log_state.fp = None
            log_state.writer = None
    write_array_log_bundle(
        log_state,
        observation_labels=observation_labels,
        actuator_ids=actuator_ids,
        control_target_labels=control_target_labels,
    )
    log_state.base_path = None
    log_state.array_data = {}
    log_state.write_csv = False
    log_state.write_arrays = False


def persist_swmm_artifacts(episode_state: EpisodeState) -> None:
    """Copy native SWMM outputs from short temp paths into artifact paths."""
    for source_path, target_path in episode_state.persistent_swmm_artifact_paths.items():
        if not os.path.exists(_fs_path(source_path)):
            continue
        _ensure_parent_dir(target_path)
        shutil.copy2(_fs_path(source_path), _fs_path(target_path))
    episode_state.persistent_swmm_artifact_paths = {}


def cleanup_episode_artifacts(
    episode_state: EpisodeState,
    *,
    had_log_base_path: bool,
) -> None:
    """Remove transient paths and any unpersisted patched input artifact."""
    patched_inp_path = episode_state.patched_inp_path
    if (
        patched_inp_path
        and not had_log_base_path
        and os.path.exists(_fs_path(patched_inp_path))
    ):
        try:
            os.remove(_fs_path(patched_inp_path))
        except OSError:
            pass
    episode_state.patched_inp_path = None
    for path in episode_state.transient_artifact_paths:
        if os.path.exists(_fs_path(path)):
            try:
                os.remove(_fs_path(path))
            except OSError:
                pass
    episode_state.transient_artifact_paths = []


def remove_persistent_episode_artifact_bundle(base_path: str | None) -> None:
    """Remove artifacts opened for an episode that never produced a step."""
    if not base_path:
        return
    for suffix in (".csv", ".npz", ".inp", "_r.inp", ".rpt", ".out"):
        path = f"{base_path}{suffix}"
        if os.path.exists(_fs_path(path)):
            try:
                os.remove(_fs_path(path))
            except OSError:
                pass
