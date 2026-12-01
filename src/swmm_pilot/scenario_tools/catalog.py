"""Generic persisted rainfall-event catalog generation and selection helpers."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import random
from typing import Any, Literal, Mapping, Sequence

from swmm_pilot.env.support.precipitation_sources import load_inp_rain_gage_series
from swmm_pilot.orchestration import EventSpec
from swmm_pilot.scenario_tools.event_splitting import (
    EventCrossValidationFold,
    EventSplitBuckets,
    build_k_fold_event_splits,
    split_event_buckets,
)
from swmm_pilot.scenario_tools.events import ScenarioEvent, build_event_specs_from_events


_DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]


def _default_repo_root() -> Path:
    return _DEFAULT_REPO_ROOT


@dataclass(frozen=True)
class CatalogEventSelection:
    """Generic rainfall-event catalog selection and split config."""

    catalog_path: Path | None = None
    years: tuple[int, ...] | None = None
    months: tuple[int, ...] | None = None
    min_duration_hours: float | None = None
    max_duration_hours: float | None = None
    min_avg_depth_mm: float | None = None
    max_avg_depth_mm: float | None = None
    min_peak_intensity_mm_per_hour: float | None = None
    max_peak_intensity_mm_per_hour: float | None = None
    sample_count: int | None = None
    sampling_mode: Literal["random", "chronological"] = "random"
    validation_split_fraction: float = 0.0
    test_split_fraction: float = 0.0
    event_split_seed: int = 42
    simulation_lead_hours: float | None = None
    simulation_tail_hours: float | None = None


@dataclass(frozen=True)
class EventCatalogBuildSpec:
    """Generic input spec for building one persisted rainfall-event catalog."""

    base_input_file: Path
    output_path: Path
    rain_gage_ids: tuple[str, ...] = ()
    catalog_name: str = "event_catalog"
    event_id_prefix: str = "event"
    catalog_years: tuple[int, ...] = (2000,)
    catalog_year_range: tuple[int, int] | None = None
    interevent_dry_hours: float = 6.0
    default_simulation_lead_hours: float = 6.0
    default_simulation_tail_hours: float = 12.0
    min_event_avg_depth_mm: float = 0.5

    def resolved_catalog_years(self) -> tuple[int, ...]:
        """Return the normalized inclusive set of years this catalog should contain."""
        return _normalize_catalog_years(
            years=self.catalog_years,
            year_range=self.catalog_year_range,
        )


@dataclass(frozen=True)
class PreparedCatalogEventSplit:
    """Prepared event buckets plus metadata resolved from a persisted catalog."""

    train_events: tuple[EventSpec, ...]
    validation_events: tuple[EventSpec, ...]
    test_events: tuple[EventSpec, ...]
    metadata: Mapping[str, Any]


@dataclass(frozen=True)
class PreparedCatalogCrossValidationFold:
    """One prepared train/validation fold resolved from a persisted catalog."""

    fold_index: int
    train_events: tuple[EventSpec, ...]
    validation_events: tuple[EventSpec, ...]
    metadata: Mapping[str, Any]


@dataclass(frozen=True)
class RainfallEventCatalogEntry:
    """One persisted rainfall event plus simple selection metadata."""

    event_id: str
    year: int
    month: int
    day: int
    rain_start: datetime
    rain_end: datetime
    duration_hours: float
    avg_depth_mm: float
    peak_intensity_mm_per_hour: float
    gage_depths_mm: Mapping[str, float]
    gage_peak_intensity_mm_per_hour: Mapping[str, float]

    @classmethod
    def from_dict(cls, row: Mapping[str, Any]) -> "RainfallEventCatalogEntry":
        """Parse one persisted catalog row into a typed entry."""
        return cls(
            event_id=str(row["event_id"]),
            year=int(row["year"]),
            month=int(row["month"]),
            day=int(row["day"]),
            rain_start=datetime.fromisoformat(str(row["rain_start"])),
            rain_end=datetime.fromisoformat(str(row["rain_end"])),
            duration_hours=float(row["duration_hours"]),
            avg_depth_mm=float(row["avg_depth_mm"]),
            peak_intensity_mm_per_hour=float(row["peak_intensity_mm_per_hour"]),
            gage_depths_mm={
                str(key): float(value) for key, value in dict(row["gage_depths_mm"]).items()
            },
            gage_peak_intensity_mm_per_hour={
                str(key): float(value)
                for key, value in dict(row["gage_peak_intensity_mm_per_hour"]).items()
            },
        )

    def as_scenario_event(
        self,
        *,
        simulation_lead_hours: float,
        simulation_tail_hours: float,
    ) -> ScenarioEvent:
        """Project catalog metadata onto the canonical user-facing event shape."""
        return ScenarioEvent(
            event_id=self.event_id,
            start=self.rain_start,
            end=self.rain_end,
            lead_hours=float(simulation_lead_hours),
            tail_hours=float(simulation_tail_hours),
            metadata={
                "avg_depth_mm": self.avg_depth_mm,
                "gage_depths_mm": dict(self.gage_depths_mm),
                "peak_intensity_mm_per_hour": self.peak_intensity_mm_per_hour,
                "gage_peak_intensity_mm_per_hour": dict(
                    self.gage_peak_intensity_mm_per_hour
                ),
            },
        )

    def to_json_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dict matching the persisted catalog schema."""
        return {
            "event_id": self.event_id,
            "year": int(self.year),
            "month": int(self.month),
            "day": int(self.day),
            "rain_start": self.rain_start.isoformat(),
            "rain_end": self.rain_end.isoformat(),
            "duration_hours": float(self.duration_hours),
            "avg_depth_mm": float(self.avg_depth_mm),
            "peak_intensity_mm_per_hour": float(self.peak_intensity_mm_per_hour),
            "gage_depths_mm": {
                str(key): float(value) for key, value in dict(self.gage_depths_mm).items()
            },
            "gage_peak_intensity_mm_per_hour": {
                str(key): float(value)
                for key, value in dict(self.gage_peak_intensity_mm_per_hour).items()
            },
        }


def resolve_catalog_path(
    *,
    shared_root: Path,
    catalog_path: Path | None,
    default_catalog_path: Path | None = None,
) -> Path:
    """Resolve an explicit or default catalog path relative to shared_root."""
    shared_root = Path(shared_root).resolve()
    if catalog_path is not None:
        candidate = Path(catalog_path)
    elif default_catalog_path is not None:
        candidate = Path(default_catalog_path)
    else:
        raise ValueError("catalog_path or default_catalog_path is required")
    if candidate.is_absolute():
        return candidate.resolve()
    shared_candidate = (shared_root / candidate).resolve()
    if shared_candidate.exists():
        return shared_candidate
    repo_candidate = (_default_repo_root() / candidate).resolve()
    if repo_candidate.exists():
        return repo_candidate
    return shared_candidate


def load_catalog_payload(catalog_path: str | Path) -> Any:
    """Load one generic event-catalog JSON payload."""
    resolved_catalog = Path(catalog_path).resolve()
    return json.loads(resolved_catalog.read_text(encoding="utf-8"))


def load_catalog_rows(catalog_path: str | Path) -> tuple[Mapping[str, Any], ...]:
    """Load generic catalog rows from a JSON payload or plain row list."""
    payload = load_catalog_payload(catalog_path)
    rows = payload if isinstance(payload, list) else payload.get("events", payload)
    return tuple(dict(row) for row in rows)


def load_event_catalog(catalog_path: str | Path) -> tuple[RainfallEventCatalogEntry, ...]:
    """Load a persisted rainfall event catalog."""
    return tuple(
        RainfallEventCatalogEntry.from_dict(row)
        for row in load_catalog_rows(catalog_path)
    )


def _resolve_simulation_buffers(
    *,
    selection: CatalogEventSelection,
    catalog_payload: Mapping[str, Any],
) -> tuple[float, float, float, float]:
    default_lead = float(catalog_payload["default_simulation_lead_hours"])
    default_tail = float(catalog_payload["default_simulation_tail_hours"])
    effective_lead = float(
        default_lead
        if selection.simulation_lead_hours is None
        else selection.simulation_lead_hours
    )
    effective_tail = float(
        default_tail
        if selection.simulation_tail_hours is None
        else selection.simulation_tail_hours
    )
    return default_lead, default_tail, effective_lead, effective_tail


def _normalize_catalog_years(
    *,
    years: Sequence[int] = (),
    year_range: tuple[int, int] | None = None,
) -> tuple[int, ...]:
    """Normalize explicit years plus one optional inclusive year range."""
    resolved_years = {int(year) for year in years}
    if year_range is not None:
        start_year = int(year_range[0])
        end_year = int(year_range[1])
        if end_year < start_year:
            raise ValueError(
                f"catalog_year_range end must be >= start, received {year_range}"
            )
        resolved_years.update(range(start_year, end_year + 1))
    if not resolved_years:
        raise ValueError("At least one catalog year is required")
    return tuple(sorted(resolved_years))


def _resolve_catalog_years(
    *,
    selection: CatalogEventSelection,
    catalog_payload: Mapping[str, Any],
) -> tuple[int, ...]:
    """Return catalog years and validate selection against them."""
    catalog_years = tuple(sorted(int(year) for year in catalog_payload["catalog_years"]))
    if selection.years is None:
        return catalog_years
    selected_years = {int(year) for year in selection.years}
    missing_years = tuple(sorted(selected_years.difference(catalog_years)))
    if missing_years:
        raise ValueError(
            f"Selection requested years {missing_years} that are not present in "
            f"catalog_years={catalog_years}."
        )
    return catalog_years


def select_event_catalog_entries(
    entries: Sequence[RainfallEventCatalogEntry],
    *,
    selection: CatalogEventSelection,
) -> tuple[RainfallEventCatalogEntry, ...]:
    """Filter persisted catalog entries by simple storm metadata."""
    years = selection.years
    months = selection.months
    min_duration_hours = selection.min_duration_hours
    max_duration_hours = selection.max_duration_hours
    min_avg_depth_mm = selection.min_avg_depth_mm
    max_avg_depth_mm = selection.max_avg_depth_mm
    min_peak_intensity_mm_per_hour = selection.min_peak_intensity_mm_per_hour
    max_peak_intensity_mm_per_hour = selection.max_peak_intensity_mm_per_hour
    limit = selection.sample_count
    sampling_mode = selection.sampling_mode
    year_set = {int(value) for value in years} if years is not None else None
    month_set = {int(value) for value in months} if months is not None else None
    selected: list[RainfallEventCatalogEntry] = []
    for entry in entries:
        if year_set is not None and entry.year not in year_set:
            continue
        if month_set is not None and entry.month not in month_set:
            continue
        if min_duration_hours is not None and entry.duration_hours < float(min_duration_hours):
            continue
        if max_duration_hours is not None and entry.duration_hours > float(max_duration_hours):
            continue
        if min_avg_depth_mm is not None and entry.avg_depth_mm < float(min_avg_depth_mm):
            continue
        if max_avg_depth_mm is not None and entry.avg_depth_mm > float(max_avg_depth_mm):
            continue
        if (
            min_peak_intensity_mm_per_hour is not None
            and entry.peak_intensity_mm_per_hour < float(min_peak_intensity_mm_per_hour)
        ):
            continue
        if (
            max_peak_intensity_mm_per_hour is not None
            and entry.peak_intensity_mm_per_hour > float(max_peak_intensity_mm_per_hour)
        ):
            continue
        selected.append(entry)
    if limit is None or len(selected) <= int(limit):
        return tuple(selected)
    capped_limit = int(limit)
    if sampling_mode == "chronological":
        return tuple(selected[:capped_limit])
    if sampling_mode == "random":
        sampled_indices = sorted(
            random.Random(selection.event_split_seed).sample(
                range(len(selected)),
                k=capped_limit,
            )
        )
        return tuple(selected[index] for index in sampled_indices)
    raise ValueError(
        "Unsupported sampling_mode "
        f"{sampling_mode!r}; expected 'random' or 'chronological'."
    )


def select_scenario_events_from_catalog(
    entries: Sequence[RainfallEventCatalogEntry],
    *,
    selection: CatalogEventSelection,
    simulation_lead_hours: float,
    simulation_tail_hours: float,
) -> tuple[ScenarioEvent, ...]:
    """Filter a catalog and return canonical user-facing scenario events."""
    return tuple(
        entry.as_scenario_event(
            simulation_lead_hours=simulation_lead_hours,
            simulation_tail_hours=simulation_tail_hours,
        )
        for entry in select_event_catalog_entries(entries, selection=selection)
    )


def _build_event_specs_for_catalog_entries(
    entries: Sequence[RainfallEventCatalogEntry],
    *,
    base_input_file: Path,
    prefix: str,
    simulation_lead_hours: float,
    simulation_tail_hours: float,
) -> tuple[EventSpec, ...]:
    return build_event_specs_from_events(
        tuple(
            entry.as_scenario_event(
                simulation_lead_hours=simulation_lead_hours,
                simulation_tail_hours=simulation_tail_hours,
            )
            for entry in entries
        ),
        prefix=prefix,
        base_input_file=base_input_file,
    )


def _prepare_catalog_selection_components(
    *,
    shared_root: Path,
    selection: CatalogEventSelection,
    base_input_file: Path,
    default_catalog_path: Path | None = None,
) -> tuple[
    Path,
    tuple[RainfallEventCatalogEntry, ...],
    dict[str, Any],
]:
    """Resolve one catalog selection into filtered entries plus shared metadata."""
    resolved_catalog = resolve_catalog_path(
        shared_root=shared_root,
        catalog_path=selection.catalog_path,
        default_catalog_path=default_catalog_path,
    )
    if not resolved_catalog.exists():
        raise FileNotFoundError(f"Event catalog does not exist: {resolved_catalog}")
    catalog_payload = load_catalog_payload(resolved_catalog)
    catalog_years = _resolve_catalog_years(
        selection=selection,
        catalog_payload=catalog_payload,
    )
    entries = tuple(
        RainfallEventCatalogEntry.from_dict(row)
        for row in catalog_payload.get("events", ())
    )
    selected_entries = select_event_catalog_entries(entries, selection=selection)
    if not selected_entries:
        raise ValueError("No events matched the configured catalog filters.")
    default_lead, default_tail, effective_lead, effective_tail = _resolve_simulation_buffers(
        selection=selection,
        catalog_payload=catalog_payload,
    )
    resolved_input = Path(base_input_file).resolve()
    metadata = {
        "event_catalog_path": str(resolved_catalog),
        "catalog_years": catalog_years,
        "event_years": tuple(selection.years or ()),
        "event_months": tuple(selection.months or ()),
        "validation_split_fraction": float(selection.validation_split_fraction),
        "test_split_fraction": float(selection.test_split_fraction),
        "event_split_seed": int(selection.event_split_seed),
        "min_duration_hours": selection.min_duration_hours,
        "max_duration_hours": selection.max_duration_hours,
        "min_avg_depth_mm": selection.min_avg_depth_mm,
        "max_avg_depth_mm": selection.max_avg_depth_mm,
        "min_peak_intensity_mm_per_hour": selection.min_peak_intensity_mm_per_hour,
        "max_peak_intensity_mm_per_hour": selection.max_peak_intensity_mm_per_hour,
        "sample_count": selection.sample_count,
        "sampling_mode": selection.sampling_mode,
        "catalog_default_simulation_lead_hours": default_lead,
        "catalog_default_simulation_tail_hours": default_tail,
        "simulation_lead_hours": effective_lead,
        "simulation_tail_hours": effective_tail,
        "selected_event_count": len(selected_entries),
        "selected_event_ids": tuple(entry.event_id for entry in selected_entries),
    }
    return resolved_input, selected_entries, metadata


def _build_holdout_split_metadata(
    *,
    base_metadata: Mapping[str, Any],
    split_buckets: EventSplitBuckets[RainfallEventCatalogEntry],
) -> dict[str, Any]:
    metadata = dict(base_metadata)
    metadata.update(
        {
            "training_event_count": len(split_buckets.train),
            "validation_event_count": len(split_buckets.validation),
            "test_event_count": len(split_buckets.test),
            "training_event_ids": tuple(entry.event_id for entry in split_buckets.train),
            "validation_event_ids": tuple(entry.event_id for entry in split_buckets.validation),
            "test_event_ids": tuple(entry.event_id for entry in split_buckets.test),
        }
    )
    return metadata


def _build_cross_validation_metadata(
    *,
    base_metadata: Mapping[str, Any],
    fold: EventCrossValidationFold[RainfallEventCatalogEntry],
    fold_count: int,
) -> dict[str, Any]:
    metadata = dict(base_metadata)
    metadata.update(
        {
            "cross_validation_fold_count": int(fold_count),
            "cross_validation_fold_index": int(fold.fold_index),
            "training_event_count": len(fold.train),
            "validation_event_count": len(fold.validation),
            "training_event_ids": tuple(entry.event_id for entry in fold.train),
            "validation_event_ids": tuple(entry.event_id for entry in fold.validation),
        }
    )
    return metadata


def prepare_catalog_event_split(
    *,
    shared_root: Path,
    selection: CatalogEventSelection,
    base_input_file: Path,
    default_catalog_path: Path | None = None,
) -> PreparedCatalogEventSplit:
    """Build explicit train, validation, and test EventSpec lists from a catalog."""
    resolved_input, selected_entries, metadata = _prepare_catalog_selection_components(
        shared_root=shared_root,
        selection=selection,
        base_input_file=base_input_file,
        default_catalog_path=default_catalog_path,
    )
    split_buckets = split_event_buckets(
        selected_entries,
        validation_fraction=selection.validation_split_fraction,
        test_fraction=selection.test_split_fraction,
        split_seed=selection.event_split_seed,
    )
    metadata = _build_holdout_split_metadata(
        base_metadata=metadata,
        split_buckets=split_buckets,
    )
    effective_lead = float(metadata["simulation_lead_hours"])
    effective_tail = float(metadata["simulation_tail_hours"])
    return PreparedCatalogEventSplit(
        train_events=_build_event_specs_for_catalog_entries(
            split_buckets.train,
            base_input_file=resolved_input,
            prefix="train",
            simulation_lead_hours=effective_lead,
            simulation_tail_hours=effective_tail,
        ),
        validation_events=_build_event_specs_for_catalog_entries(
            split_buckets.validation,
            base_input_file=resolved_input,
            prefix="val",
            simulation_lead_hours=effective_lead,
            simulation_tail_hours=effective_tail,
        ),
        test_events=_build_event_specs_for_catalog_entries(
            split_buckets.test,
            base_input_file=resolved_input,
            prefix="test",
            simulation_lead_hours=effective_lead,
            simulation_tail_hours=effective_tail,
        ),
        metadata=metadata,
    )


def prepare_catalog_cross_validation_folds(
    *,
    shared_root: Path,
    selection: CatalogEventSelection,
    base_input_file: Path,
    num_folds: int,
    default_catalog_path: Path | None = None,
) -> tuple[PreparedCatalogCrossValidationFold, ...]:
    """Build explicit train/validation folds from a persisted event catalog."""
    resolved_input, selected_entries, metadata = _prepare_catalog_selection_components(
        shared_root=shared_root,
        selection=selection,
        base_input_file=base_input_file,
        default_catalog_path=default_catalog_path,
    )
    effective_lead = float(metadata["simulation_lead_hours"])
    effective_tail = float(metadata["simulation_tail_hours"])
    folds = build_k_fold_event_splits(
        selected_entries,
        num_folds=num_folds,
        split_seed=selection.event_split_seed,
    )
    prepared_folds: list[PreparedCatalogCrossValidationFold] = []
    for fold in folds:
        fold_metadata = _build_cross_validation_metadata(
            base_metadata=metadata,
            fold=fold,
            fold_count=num_folds,
        )
        prepared_folds.append(
            PreparedCatalogCrossValidationFold(
                fold_index=fold.fold_index,
                train_events=_build_event_specs_for_catalog_entries(
                    fold.train,
                    base_input_file=resolved_input,
                    prefix=f"train_fold_{fold.fold_index}",
                    simulation_lead_hours=effective_lead,
                    simulation_tail_hours=effective_tail,
                ),
                validation_events=_build_event_specs_for_catalog_entries(
                    fold.validation,
                    base_input_file=resolved_input,
                    prefix=f"val_fold_{fold.fold_index}",
                    simulation_lead_hours=effective_lead,
                    simulation_tail_hours=effective_tail,
                ),
                metadata=fold_metadata,
            )
        )
    return tuple(prepared_folds)


def prepare_catalog_events(
    *,
    shared_root: Path,
    selection: CatalogEventSelection,
    base_input_file: Path,
    default_catalog_path: Path | None = None,
) -> tuple[tuple[EventSpec, ...], tuple[EventSpec, ...], dict[str, Any]]:
    """Build explicit train/eval EventSpec lists from a persisted event catalog."""
    resolved_input, selected_entries, metadata = _prepare_catalog_selection_components(
        shared_root=shared_root,
        selection=selection,
        base_input_file=base_input_file,
        default_catalog_path=default_catalog_path,
    )
    split_buckets = split_event_buckets(
        selected_entries,
        validation_fraction=selection.validation_split_fraction,
        test_fraction=selection.test_split_fraction,
        split_seed=selection.event_split_seed,
    )
    try:
        eval_entries, eval_source = split_buckets.resolve_two_way_holdout()
    except ValueError as exc:
        raise ValueError(
            "prepare_catalog_events returns only train/eval buckets. Use either "
            "validation_split_fraction or test_split_fraction for a two-way split, "
            "or switch to prepare_catalog_cross_validation_folds or "
            "prepare_catalog_event_split for more explicit splitting."
        ) from exc
    metadata = _build_holdout_split_metadata(
        base_metadata=metadata,
        split_buckets=split_buckets,
    )
    effective_lead = float(metadata["simulation_lead_hours"])
    effective_tail = float(metadata["simulation_tail_hours"])
    train_events = _build_event_specs_for_catalog_entries(
        split_buckets.train,
        base_input_file=resolved_input,
        prefix="train",
        simulation_lead_hours=effective_lead,
        simulation_tail_hours=effective_tail,
    )
    eval_events = _build_event_specs_for_catalog_entries(
        eval_entries,
        base_input_file=resolved_input,
        prefix="eval",
        simulation_lead_hours=effective_lead,
        simulation_tail_hours=effective_tail,
    )
    metadata = dict(metadata)
    metadata["evaluation_split_source"] = eval_source
    metadata["evaluation_event_count"] = len(eval_entries)
    metadata["evaluation_event_ids"] = tuple(entry.event_id for entry in eval_entries)
    return train_events, eval_events, metadata


def build_event_catalog_entries(
    *,
    base_input_file: Path,
    rain_gage_ids: Sequence[str] = (),
    event_id_prefix: str = "event",
    catalog_years: Sequence[int] = (2000,),
    interevent_dry_hours: float = 6.0,
    min_event_avg_depth_mm: float = 0.5,
) -> tuple[RainfallEventCatalogEntry, ...]:
    """Build catalog entries from the rainfall source files for one or more years."""
    rain_gages = load_inp_rain_gage_series(
        str(Path(base_input_file).resolve()),
        clip_to_event_window=False,
    )
    year_set = set(_normalize_catalog_years(years=catalog_years))
    rainy_intervals: list[tuple[datetime, datetime, str, float, float]] = []
    for gage_name in rain_gages.gage_names():
        for interval in rain_gages.intervals(gage_name):
            if interval.end.year not in year_set and interval.start.year not in year_set:
                continue
            if interval.depth_mm <= 0.0:
                continue
            rainy_intervals.append(
                (
                    interval.start,
                    interval.end,
                    gage_name,
                    float(interval.depth_mm),
                    float(interval.rate_mm_per_hour),
                )
            )
    rainy_intervals.sort(key=lambda row: (row[0], row[1], row[2]))
    if not rainy_intervals:
        return ()

    tracked_gage_ids = tuple(str(gage_id) for gage_id in rain_gage_ids)
    dry_gap_seconds = float(interevent_dry_hours) * 3600.0
    events: list[RainfallEventCatalogEntry] = []

    rain_start, rain_end, gage_name, interval_depth, peak_rate = rainy_intervals[0]
    gage_depths: dict[str, float] = {gage_name: float(interval_depth)}
    gage_peaks: dict[str, float] = {gage_name: float(peak_rate)}
    aggregate_peak_rate = float(peak_rate)

    def _average_depth_from_gages(values: Mapping[str, float]) -> float:
        if tracked_gage_ids:
            return sum(float(values.get(gage_id, 0.0)) for gage_id in tracked_gage_ids) / float(
                len(tracked_gage_ids)
            )
        if not values:
            return 0.0
        return sum(float(value) for value in values.values()) / float(len(values))

    def _event_id_for_start(start: datetime) -> str:
        return f"{event_id_prefix}_{start:%Y%m%d_%H%M}"

    def _flush_event() -> None:
        nonlocal rain_start, rain_end, aggregate_peak_rate, gage_depths, gage_peaks
        avg_depth = _average_depth_from_gages(gage_depths)
        if avg_depth < float(min_event_avg_depth_mm):
            return
        duration_hours = float((rain_end - rain_start).total_seconds() / 3600.0)
        events.append(
            RainfallEventCatalogEntry(
                event_id=_event_id_for_start(rain_start),
                year=int(rain_end.year),
                month=int(rain_end.month),
                day=int(rain_end.day),
                rain_start=rain_start,
                rain_end=rain_end,
                duration_hours=duration_hours,
                avg_depth_mm=float(avg_depth),
                peak_intensity_mm_per_hour=float(aggregate_peak_rate),
                gage_depths_mm=dict(sorted(gage_depths.items())),
                gage_peak_intensity_mm_per_hour=dict(sorted(gage_peaks.items())),
            )
        )

    for start, end, interval_gage, interval_depth, interval_peak in rainy_intervals[1:]:
        dry_gap = (start - rain_end).total_seconds()
        if dry_gap > dry_gap_seconds:
            _flush_event()
            rain_start = start
            rain_end = end
            aggregate_peak_rate = float(interval_peak)
            gage_depths = {interval_gage: float(interval_depth)}
            gage_peaks = {interval_gage: float(interval_peak)}
            continue
        rain_end = max(rain_end, end)
        aggregate_peak_rate = max(aggregate_peak_rate, float(interval_peak))
        gage_depths[interval_gage] = gage_depths.get(interval_gage, 0.0) + float(interval_depth)
        gage_peaks[interval_gage] = max(gage_peaks.get(interval_gage, 0.0), float(interval_peak))
    _flush_event()
    return tuple(events)


def write_event_catalog(*, spec: EventCatalogBuildSpec) -> Path:
    """Build and write one persisted rainfall event catalog JSON file."""
    resolved_input = Path(spec.base_input_file).resolve()
    resolved_output = Path(spec.output_path).resolve()
    resolved_years = spec.resolved_catalog_years()
    events = build_event_catalog_entries(
        base_input_file=resolved_input,
        rain_gage_ids=spec.rain_gage_ids,
        event_id_prefix=spec.event_id_prefix,
        catalog_years=resolved_years,
        interevent_dry_hours=float(spec.interevent_dry_hours),
        min_event_avg_depth_mm=float(spec.min_event_avg_depth_mm),
    )
    payload = {
        "catalog_name": str(spec.catalog_name),
        "catalog_years": list(resolved_years),
        "interevent_dry_hours": float(spec.interevent_dry_hours),
        "default_simulation_lead_hours": float(spec.default_simulation_lead_hours),
        "default_simulation_tail_hours": float(spec.default_simulation_tail_hours),
        "min_event_avg_depth_mm": float(spec.min_event_avg_depth_mm),
        "source_inp": resolved_input.name,  # file name only, no machine-specific path
        "rain_gage_ids": list(spec.rain_gage_ids),
        "event_count": len(events),
        "events": [event.to_json_dict() for event in events],
    }
    resolved_output.parent.mkdir(parents=True, exist_ok=True)
    resolved_output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return resolved_output


__all__ = [
    "CatalogEventSelection",
    "EventCatalogBuildSpec",
    "PreparedCatalogCrossValidationFold",
    "PreparedCatalogEventSplit",
    "RainfallEventCatalogEntry",
    "build_event_catalog_entries",
    "load_catalog_payload",
    "load_catalog_rows",
    "load_event_catalog",
    "prepare_catalog_cross_validation_folds",
    "prepare_catalog_event_split",
    "prepare_catalog_events",
    "resolve_catalog_path",
    "select_event_catalog_entries",
    "select_scenario_events_from_catalog",
    "write_event_catalog",
]
