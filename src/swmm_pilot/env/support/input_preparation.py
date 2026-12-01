"""Helpers for env-side input preparation before one SwmmGym episode."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from swmm_pilot.env.support.artifacts import _ensure_parent_dir, _fs_path
from swmm_pilot.env.signal_registry import parse_signal_reference
from swmm_pilot.swmm_input import render_resolved_file_references, render_supported_inp_overrides


@dataclass(frozen=True)
class PreparedEnvInput:
    """Prepared input paths for one episode reset."""

    run_inp_path: str
    patched_inp_path: str | None = None
    transient_artifact_paths: tuple[str, ...] = ()


def _strip_inp_comment(line: str) -> str:
    """Return the INP content before any inline SWMM comment."""
    return line.split(";", 1)[0].rstrip("\n")


def _entity_ids_from_refs(refs: Sequence[str] | None, entity: str) -> list[str]:
    """Extract stable unique entity ids for one entity type from signal refs."""
    if refs is None:
        return []
    seen: set[str] = set()
    ids: list[str] = []
    for ref in refs:
        signal_ref = parse_signal_reference(ref)
        if signal_ref.entity != entity or signal_ref.entity_id is None:
            continue
        if signal_ref.entity_id in seen:
            continue
        seen.add(signal_ref.entity_id)
        ids.append(signal_ref.entity_id)
    return ids


def collect_required_reporting_ids(
    signal_refs: Sequence[str] | None,
) -> dict[str, list[str]]:
    """Collect report entity ids required by the provided signal refs."""
    required = {"NODES": [], "LINKS": [], "SUBCATCHMENTS": []}
    entity_map = {
        "NODES": "node",
        "LINKS": "link",
        "SUBCATCHMENTS": "subcatchment",
    }
    for report_key, entity in entity_map.items():
        required[report_key] = _entity_ids_from_refs(signal_refs, entity)
    return required


def merge_signal_refs(*signal_groups: Sequence[str] | None) -> tuple[str, ...]:
    """Merge multiple signal-ref groups while preserving first-seen order."""
    merged: list[str] = []
    seen: set[str] = set()
    for group in signal_groups:
        if group is None:
            continue
        for ref in group:
            if ref in seen:
                continue
            seen.add(ref)
            merged.append(ref)
    return tuple(merged)


def parse_report_targets(raw_line: str) -> list[str]:
    """Parse one `[REPORT]` target line into report targets."""
    content = _strip_inp_comment(raw_line).strip()
    if not content:
        return []
    parts = content.split()
    if len(parts) < 2:
        return []
    return parts[1:]


def _normalize_report_targets(
    report_targets: Mapping[str, Sequence[str] | str] | None,
) -> dict[str, list[str] | str]:
    """Normalize explicit report target overrides to SWMM report-section keys."""
    normalized: dict[str, list[str] | str] = {}
    if report_targets is None:
        return normalized
    for raw_key, raw_targets in report_targets.items():
        key = str(raw_key).strip().upper()
        if key not in {"NODES", "LINKS", "SUBCATCHMENTS"}:
            raise ValueError(
                "report_targets keys must be one of 'NODES', 'LINKS', or "
                f"'SUBCATCHMENTS', got {raw_key!r}."
            )
        if isinstance(raw_targets, str):
            marker = raw_targets.strip().upper()
            if marker not in {"ALL", "NONE"}:
                raise ValueError(
                    f"report_targets[{raw_key!r}] must be 'ALL', 'NONE', or a sequence of ids."
                )
            normalized[key] = marker
            continue
        unique_targets: list[str] = []
        seen: set[str] = set()
        for target in raw_targets:
            target_id = str(target).strip()
            if not target_id or target_id in seen:
                continue
            seen.add(target_id)
            unique_targets.append(target_id)
        normalized[key] = unique_targets
    return normalized


def patch_report_section(
    inp_text: str,
    *,
    signal_refs: Sequence[str] | None,
    report_targets: Mapping[str, Sequence[str] | str] | None = None,
) -> str:
    """Return INP text with explicit `[REPORT]` targets for required objects."""
    required = collect_required_reporting_ids(signal_refs)
    explicit_targets = _normalize_report_targets(report_targets)
    if not any(required.values()) and not explicit_targets:
        return inp_text

    lines = inp_text.splitlines(keepends=True)
    report_start = None
    report_end = len(lines)
    for idx, line in enumerate(lines):
        if _strip_inp_comment(line).strip().upper() == "[REPORT]":
            report_start = idx
            break
    if report_start is not None:
        for idx in range(report_start + 1, len(lines)):
            stripped = _strip_inp_comment(lines[idx]).strip()
            if stripped.startswith("[") and stripped.endswith("]"):
                report_end = idx
                break

    report_lines = lines[report_start + 1 : report_end] if report_start is not None else []
    updated_targets: dict[str, list[str] | str] = {}
    target_line_index: dict[str, int] = {}
    for idx, line in enumerate(report_lines):
        content = _strip_inp_comment(line).strip()
        if not content:
            continue
        parts = content.split()
        key = parts[0].upper()
        if key not in required:
            continue
        target_line_index[key] = idx
    for key, ids in required.items():
        updated_targets[key] = explicit_targets.get(key, ids)

    new_report_lines = list(report_lines)
    for key, targets in updated_targets.items():
        if targets == "ALL":
            new_line = f"{key} ALL\n"
        elif targets == "NONE":
            new_line = f"{key} NONE\n"
        else:
            target_ids = list(targets)
            if target_ids:
                new_line = f"{key} {' '.join(target_ids)}\n"
            else:
                new_line = f"{key} NONE\n"
        if key in target_line_index:
            new_report_lines[target_line_index[key]] = new_line
        else:
            if new_report_lines and not new_report_lines[-1].endswith("\n"):
                new_report_lines[-1] = f"{new_report_lines[-1]}\n"
            new_report_lines.append(new_line)

    if report_start is None:
        if lines and not lines[-1].endswith("\n"):
            lines[-1] = f"{lines[-1]}\n"
        if lines and lines[-1].strip():
            lines.append("\n")
        lines.append("[REPORT]\n")
        lines.extend(new_report_lines)
        return "".join(lines)

    return "".join(lines[: report_start + 1] + new_report_lines + lines[report_end:])


def prepare_reporting_input(
    *,
    inp_path: str,
    observation_spec: Sequence[str],
    log_spec: Sequence[str] | None,
    signal_refs: Sequence[str] | None = None,
    report_targets: Mapping[str, Sequence[str] | str] | None = None,
    auto_configure: bool,
    artifact_base_path: str | None,
    input_overrides: Mapping[str, Any] | None = None,
) -> PreparedEnvInput:
    """Return the original INP or a prepared copy with runtime input patches."""
    if not auto_configure and not input_overrides and not report_targets:
        return PreparedEnvInput(run_inp_path=inp_path)

    with open(_fs_path(inp_path), "r", encoding="utf-8") as fp:
        original_text = fp.read()
    patched_text = render_supported_inp_overrides(original_text, input_overrides or {})
    patched_text = render_resolved_file_references(patched_text, Path(inp_path).parent)
    effective_signal_refs = (
        tuple(signal_refs)
        if signal_refs is not None
        else merge_signal_refs(observation_spec, log_spec)
    )
    if auto_configure or report_targets:
        patched_text = patch_report_section(
            patched_text,
            signal_refs=effective_signal_refs,
            report_targets=report_targets,
        )
    if patched_text == original_text:
        return PreparedEnvInput(run_inp_path=inp_path)

    fd, patched_path = tempfile.mkstemp(prefix="env_prepared_", suffix=".inp")
    os.close(fd)
    with open(_fs_path(patched_path), "w", encoding="utf-8", newline="") as fp:
        fp.write(patched_text)

    patched_inp_path: str | None
    if artifact_base_path:
        artifact_patched_path = f"{artifact_base_path}_r.inp"
        _ensure_parent_dir(artifact_patched_path)
        with open(_fs_path(artifact_patched_path), "w", encoding="utf-8", newline="") as fp:
            fp.write(patched_text)
        patched_inp_path = artifact_patched_path
    else:
        patched_inp_path = patched_path

    return PreparedEnvInput(
        run_inp_path=patched_path,
        patched_inp_path=patched_inp_path,
        transient_artifact_paths=(patched_path,),
    )
