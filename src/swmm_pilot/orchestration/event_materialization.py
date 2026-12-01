"""Run-event materialization and execution-unit construction helpers."""

from __future__ import annotations

import json
from pathlib import Path

from swmm_pilot._json import _write_json
from swmm_pilot.swmm_input import copy_input_bundle, validate_supported_inp_overrides

from .orchestration_models import EventSpec, ExecutionUnit, ResolvedEvent, RunSpec, SchedulerContext


def _materialize_base_input(source_input: Path, run_root: Path) -> Path:
    """Copy one base input and sibling support files once for the run."""
    return copy_input_bundle(source_input, run_root / "inputs")


def _event_catalog_path(run_root: Path) -> Path:
    """Return the run-level event catalog path."""
    return run_root / "events.json"


def _write_event_catalog_entry(
    run_root: Path,
    *,
    event_spec: EventSpec,
    resolved_input_file: Path,
) -> None:
    """Upsert one event into the compact run-level event catalog."""
    catalog_path = _event_catalog_path(run_root)
    events: list[dict] = []
    if catalog_path.exists():
        existing = json.loads(catalog_path.read_text(encoding="utf-8"))
        events = list(existing.get("events", []))
    events = [event for event in events if event.get("event_id") != event_spec.event_id]
    events.append(
        {
            "event_id": event_spec.event_id,
            "source_input_file": event_spec.base_input_file,
            "inp_path": resolved_input_file,
            "input_overrides": dict(event_spec.overrides),
            "tags": dict(event_spec.tags),
            "metadata": dict(event_spec.metadata),
        }
    )
    _write_json(catalog_path, {"events": events})


def materialize_event(
    event_spec: EventSpec,
    run_spec: RunSpec,
    run_root: Path,
) -> ResolvedEvent:
    """Resolve one declarative event into a lightweight run-folder event config."""
    validate_supported_inp_overrides(event_spec.overrides)
    resolved_input_file = _materialize_base_input(event_spec.base_input_file, run_root)
    _write_event_catalog_entry(
        run_root,
        event_spec=event_spec,
        resolved_input_file=resolved_input_file,
    )
    event_metadata = {
        **dict(run_spec.metadata),
        **dict(event_spec.metadata),
        "input_overrides": dict(event_spec.overrides),
    }
    resolved_event = ResolvedEvent(
        event_id=event_spec.event_id,
        source_input_file=event_spec.base_input_file,
        resolved_input_file=resolved_input_file,
        work_dir=run_root,
        tags=dict(event_spec.tags),
        metadata=event_metadata,
    )
    return resolved_event


def build_execution_unit(
    resolved_event: ResolvedEvent,
    run_spec: RunSpec,
    scheduler_context: SchedulerContext,
    run_id: str,
) -> ExecutionUnit:
    """Translate one resolved event into one adapter-facing execution unit."""
    env_config = dict(run_spec.env_config)
    env_config["inp_path"] = str(resolved_event.resolved_input_file)
    input_overrides = resolved_event.metadata.get("input_overrides")
    event_cfg = {"inp_path": str(resolved_event.resolved_input_file)}
    if input_overrides:
        event_cfg["input_overrides"] = input_overrides
    env_config["event_map"] = {resolved_event.event_id: event_cfg}
    env_config["event_order"] = [resolved_event.event_id]
    return ExecutionUnit(
        experiment_id=run_spec.experiment_id,
        run_id=run_id,
        event_id=resolved_event.event_id,
        resolved_input_file=resolved_event.resolved_input_file,
        work_dir=resolved_event.work_dir,
        env_config=env_config,
        backend=run_spec.resolved_backend,
        backend_config=dict(run_spec.resolved_backend_config),
        scheduler_context=scheduler_context,
        event_tags=dict(resolved_event.tags),
        event_metadata=dict(resolved_event.metadata),
    )
