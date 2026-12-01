"""Scenario event helpers for authoring and EventSpec compilation."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Mapping, Sequence

from swmm_pilot.env.support.precipitation_sources import load_inp_rain_gage_series
from swmm_pilot.orchestration import EventSpec


EVENT_META_START = "event_start"
EVENT_META_END = "event_end"
EVENT_META_WINDOW_START = "window_start"
EVENT_META_WINDOW_END = "window_end"
EVENT_META_LEAD_HOURS = "lead_hours"
EVENT_META_TAIL_HOURS = "tail_hours"
EVENT_META_AVG_DEPTH_MM = "avg_depth_mm"
EVENT_META_GAGE_DEPTHS_MM = "gage_depths_mm"


@dataclass(frozen=True)
class ScenarioEvent:
    """User-facing event definition with optional per-event buffer overrides."""

    start: datetime | str
    end: datetime | str
    event_id: str | None = None
    lead_hours: float | None = None
    tail_hours: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


def _coerce_datetime(value: datetime | str) -> datetime:
    """Accept datetime objects or ISO-like datetime strings."""
    if isinstance(value, datetime):
        return value
    return datetime.fromisoformat(str(value).strip())


def _build_event_metadata(
    *,
    event_start: datetime,
    event_end: datetime,
    window_start: datetime,
    window_end: datetime,
    lead_hours: float,
    tail_hours: float,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    payload = {
        EVENT_META_START: event_start.isoformat(),
        EVENT_META_END: event_end.isoformat(),
        EVENT_META_WINDOW_START: window_start.isoformat(),
        EVENT_META_WINDOW_END: window_end.isoformat(),
        EVENT_META_LEAD_HOURS: float(lead_hours),
        EVENT_META_TAIL_HOURS: float(tail_hours),
    }
    if extra:
        payload.update(dict(extra))
    return payload


def event_window_seconds(event: EventSpec) -> float | None:
    """Return the full simulation-window duration in seconds when available."""
    metadata = dict(event.metadata or {})
    window_start = metadata.get(EVENT_META_WINDOW_START)
    window_end = metadata.get(EVENT_META_WINDOW_END)
    if window_start is not None and window_end is not None:
        start_dt = datetime.fromisoformat(str(window_start))
        end_dt = datetime.fromisoformat(str(window_end))
        return max(0.0, (end_dt - start_dt).total_seconds())
    options = dict((event.overrides or {}).get("options") or {})
    start_date = options.get("START_DATE")
    start_time = options.get("START_TIME")
    end_date = options.get("END_DATE")
    end_time = options.get("END_TIME")
    if not all((start_date, start_time, end_date, end_time)):
        return None
    start_dt = datetime.strptime(f"{start_date} {start_time}", "%m/%d/%Y %H:%M:%S")
    end_dt = datetime.strptime(f"{end_date} {end_time}", "%m/%d/%Y %H:%M:%S")
    return max(0.0, (end_dt - start_dt).total_seconds())


def max_control_steps_per_event(
    *,
    control_interval_sec: int,
    event_duration_days: int | None = None,
    events: Sequence[EventSpec] | None = None,
) -> int:
    """Return the max episode length implied by explicit events or a fixed duration."""
    interval = max(1, int(control_interval_sec))
    if events:
        durations = [
            duration
            for duration in (event_window_seconds(event) for event in events)
            if duration is not None
        ]
        if durations:
            return max(1, int(max(durations) // interval))
    if event_duration_days is None:
        raise ValueError("event_duration_days is required when explicit event windows are unavailable")
    total_seconds = int(event_duration_days) * 24 * 60 * 60
    return max(1, total_seconds // interval)


def build_event_specs(
    event_dates: Sequence[str] | None = None,
    *,
    prefix: str,
    base_input_file: Path,
    event_duration_days: int | None = None,
) -> tuple[EventSpec, ...]:
    """Build explicit EventSpec objects from date strings and fixed-duration windows."""
    if not event_dates:
        return ()
    if event_duration_days is None:
        raise ValueError("event_duration_days is required when building from event_dates")
    events = tuple(
        ScenarioEvent(
            start=datetime.strptime(str(event_date), "%d.%m.%Y"),
            end=datetime.strptime(str(event_date), "%d.%m.%Y")
            + timedelta(days=int(event_duration_days)),
            event_id=f"{prefix}_{datetime.strptime(str(event_date), '%d.%m.%Y'):%Y%m%d}_0000_{index:03d}",
        )
        for index, event_date in enumerate(event_dates)
    )
    return build_event_specs_from_events(
        events,
        prefix=prefix,
        base_input_file=base_input_file,
    )


def build_event_specs_from_events(
    events: Sequence[ScenarioEvent],
    *,
    prefix: str,
    base_input_file: Path,
    lead_hours: float = 0.0,
    tail_hours: float = 0.0,
) -> tuple[EventSpec, ...]:
    """Build EventSpecs from canonical user-facing event definitions."""
    resolved_input = Path(base_input_file).resolve()
    specs: list[EventSpec] = []
    for index, event in enumerate(events):
        event_start = _coerce_datetime(event.start)
        event_end = _coerce_datetime(event.end)
        event_lead = float(lead_hours if event.lead_hours is None else event.lead_hours)
        event_tail = float(tail_hours if event.tail_hours is None else event.tail_hours)
        window_start = event_start - timedelta(hours=event_lead)
        window_end = event_end + timedelta(hours=event_tail)
        event_id = event.event_id or f"{prefix}_{window_end:%Y%m%d_%H%M}_{index:03d}"
        specs.append(
            EventSpec(
                event_id=str(event_id),
                base_input_file=resolved_input,
                overrides={
                    "options": {
                        "START_DATE": window_start.strftime("%m/%d/%Y"),
                        "START_TIME": window_start.strftime("%H:%M:%S"),
                        "END_DATE": window_end.strftime("%m/%d/%Y"),
                        "END_TIME": window_end.strftime("%H:%M:%S"),
                    }
                },
                metadata=_build_event_metadata(
                    event_start=event_start,
                    event_end=event_end,
                    window_start=window_start,
                    window_end=window_end,
                    lead_hours=event_lead,
                    tail_hours=event_tail,
                    extra=event.metadata,
                ),
            )
        )
    return tuple(specs)


def build_buffered_event_specs(
    event_ranges: Sequence[tuple[datetime | str, datetime | str]],
    *,
    prefix: str,
    base_input_file: Path,
    lead_hours: float = 0.0,
    tail_hours: float = 0.0,
) -> tuple[EventSpec, ...]:
    """Build EventSpecs from explicit event ranges plus optional lead/tail buffers."""
    return build_event_specs_from_events(
        tuple(ScenarioEvent(start=start, end=end) for start, end in event_ranges),
        prefix=prefix,
        base_input_file=base_input_file,
        lead_hours=lead_hours,
        tail_hours=tail_hours,
    )


def build_scenario_events_from_inp(
    *,
    base_input_file: Path,
    year: int = 2000,
    interevent_dry_hours: float = 6.0,
    lead_hours: float = 6.0,
    tail_hours: float = 12.0,
) -> tuple[ScenarioEvent, ...]:
    """Build rainfall-driven ScenarioEvents from a SWMM input rain source."""
    rain_gages = load_inp_rain_gage_series(
        str(Path(base_input_file).resolve()),
        clip_to_event_window=False,
    )
    rainy_intervals: list[tuple[datetime, datetime, float]] = []
    for gage_name in rain_gages.gage_names():
        for interval in rain_gages.intervals(gage_name):
            if interval.end.year != year and interval.start.year != year:
                continue
            if interval.depth_mm <= 0.0:
                continue
            rainy_intervals.append((interval.start, interval.end, float(interval.depth_mm)))
    rainy_intervals.sort(key=lambda row: (row[0], row[1]))
    if not rainy_intervals:
        return ()

    dry_gap = timedelta(hours=float(interevent_dry_hours))
    events: list[ScenarioEvent] = []

    rain_start, rain_end, total_depth = rainy_intervals[0]
    interval_count = 1
    for start, end, depth in rainy_intervals[1:]:
        if start - rain_end > dry_gap:
            events.append(
                ScenarioEvent(
                    start=rain_start,
                    end=rain_end,
                    lead_hours=float(lead_hours),
                    tail_hours=float(tail_hours),
                    metadata={
                        EVENT_META_AVG_DEPTH_MM: total_depth / float(interval_count),
                    },
                )
            )
            rain_start, rain_end, total_depth = start, end, depth
            interval_count = 1
            continue
        rain_end = max(rain_end, end)
        total_depth += depth
        interval_count += 1
    events.append(
        ScenarioEvent(
            start=rain_start,
            end=rain_end,
            lead_hours=float(lead_hours),
            tail_hours=float(tail_hours),
            metadata={
                EVENT_META_AVG_DEPTH_MM: total_depth / float(interval_count),
            },
        )
    )
    return tuple(events)


__all__ = [
    "ScenarioEvent",
    "build_buffered_event_specs",
    "build_event_specs",
    "build_event_specs_from_events",
    "build_scenario_events_from_inp",
    "event_window_seconds",
    "max_control_steps_per_event",
]
