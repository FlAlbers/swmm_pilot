"""Precipitation forecast sources for observation features."""

from __future__ import annotations

import csv
import shlex
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


_EPOCH = datetime(1970, 1, 1)


@dataclass(frozen=True)
class _RainGage:
    name: str
    data_format: str
    interval_min: int
    scf: float
    source_type: str
    source_name: str
    external_series_name: str | None = None


@dataclass(frozen=True)
class _RainIntervalSeries:
    starts_s: np.ndarray
    ends_s: np.ndarray
    rates_mm_per_s: np.ndarray

    def depth_mm(self, current_time: datetime, horizon_min: int) -> float:
        """Return precipitation depth over one future horizon."""
        if horizon_min <= 0 or self.starts_s.size == 0:
            return 0.0
        start_s = _seconds(current_time)
        end_s = start_s + float(horizon_min) * 60.0
        left = int(np.searchsorted(self.ends_s, start_s, side="right"))
        right = int(np.searchsorted(self.starts_s, end_s, side="left"))
        if right <= left:
            return 0.0
        starts = np.maximum(self.starts_s[left:right], start_s)
        ends = np.minimum(self.ends_s[left:right], end_s)
        durations = np.maximum(ends - starts, 0.0)
        return float(np.sum(durations * self.rates_mm_per_s[left:right]))

    def rate_mm_per_hour(self, current_time: datetime) -> float:
        """Return the instantaneous interval rate at one timestamp."""
        if self.starts_s.size == 0:
            return 0.0
        current_s = _seconds(current_time)
        index = int(np.searchsorted(self.starts_s, current_s, side="right")) - 1
        if index < 0 or current_s >= float(self.ends_s[index]):
            return 0.0
        return float(self.rates_mm_per_s[index] * 3600.0)


def _empty_interval_series() -> _RainIntervalSeries:
    """Return an empty rainfall series that resolves to zero everywhere."""
    empty = np.asarray([], dtype=np.float64)
    return _RainIntervalSeries(
        starts_s=empty,
        ends_s=empty,
        rates_mm_per_s=empty,
    )


@dataclass(frozen=True)
class RainInterval:
    """One rainfall interval with explicit timestamps and depth/rate values."""

    start: datetime
    end: datetime
    depth_mm: float
    rate_mm_per_hour: float


@dataclass(frozen=True)
class RainGageSeriesCollection:
    """Rain-gage interval series loaded from one SWMM input."""

    series_by_name: Mapping[str, _RainIntervalSeries]

    def gage_names(self) -> tuple[str, ...]:
        """Return all configured gage ids in stable order."""
        return tuple(self.series_by_name.keys())

    def rate_mm_per_hour(self, gage_name: str, current_time: datetime) -> float:
        """Return the active rainfall rate for one gage at one timestamp."""
        series = self.series_by_name.get(gage_name)
        if series is None:
            raise KeyError(f"Unknown rain gage '{gage_name}'.")
        return float(series.rate_mm_per_hour(current_time))

    def past_depth_mm(self, gage_name: str, current_time: datetime, window_min: int) -> float:
        """Return rainfall depth over one past window for one gage."""
        series = self.series_by_name.get(gage_name)
        if series is None:
            raise KeyError(f"Unknown rain gage '{gage_name}'.")
        if window_min <= 0:
            return 0.0
        return float(series.depth_mm(current_time - timedelta(minutes=int(window_min)), window_min))

    def intervals(self, gage_name: str) -> tuple[RainInterval, ...]:
        """Return explicit rainfall intervals for one gage."""
        series = self.series_by_name.get(gage_name)
        if series is None:
            raise KeyError(f"Unknown rain gage '{gage_name}'.")
        intervals: list[RainInterval] = []
        for start_s, end_s, rate_mm_per_s in zip(
            series.starts_s,
            series.ends_s,
            series.rates_mm_per_s,
        ):
            start = _datetime_from_seconds(float(start_s))
            end = _datetime_from_seconds(float(end_s))
            depth_mm = float(max(end_s - start_s, 0.0) * rate_mm_per_s)
            intervals.append(
                RainInterval(
                    start=start,
                    end=end,
                    depth_mm=depth_mm,
                    rate_mm_per_hour=float(rate_mm_per_s * 3600.0),
                )
            )
        return tuple(intervals)


@dataclass(frozen=True)
class PrecipitationForecast:
    """Weighted precipitation forecast over one or more rainfall series."""

    series: tuple[_RainIntervalSeries, ...]
    weights: tuple[float, ...]

    def depth_mm(self, current_time: datetime, horizon_min: int) -> float:
        """Return weighted mean precipitation depth over one future horizon."""
        if not self.series:
            return 0.0
        total_weight = float(sum(self.weights))
        if total_weight <= 0.0:
            return 0.0
        weighted_depth = 0.0
        for series, weight in zip(self.series, self.weights):
            weighted_depth += float(weight) * series.depth_mm(current_time, horizon_min)
        return float(weighted_depth / total_weight)


def build_precipitation_forecast(
    config: Mapping[str, Any] | str | None,
    *,
    inp_path: str,
    forecast_path: str | None = None,
    horizon_min: int | None = None,
    cacheable: bool = True,
) -> PrecipitationForecast | None:
    """Build a precipitation forecast from env configuration."""
    if config is None:
        return None
    if isinstance(config, str):
        config = {"source": config}
    configured_horizon = config.get("horizon_min", config.get("max_horizon_min"))
    if configured_horizon is not None:
        horizon_min = max(int(horizon_min or 0), int(configured_horizon))
    source = str(config.get("source", "none")).lower()
    if source in {"none", "off", "disabled"}:
        return None
    if source in {"inp_perfect", "perfect", "inp"}:
        loader = (
            load_inp_perfect_forecast
            if cacheable
            else load_inp_perfect_forecast_uncached
        )
        return loader(str(Path(inp_path).resolve()), horizon_min=horizon_min)
    if source == "csv":
        path = forecast_path or config.get("path")
        if not path:
            raise ValueError("CSV precipitation forecast requires a forecast path.")
        return load_csv_precipitation_forecast(
            str(Path(path).resolve()),
            value_format=str(config.get("format", "intensity")),
            timestamp_column=str(config.get("timestamp_column", "timestamp")),
            value_column=str(config.get("value_column", "rainfall_mm_per_hour")),
        )
    raise ValueError(f"Unsupported precipitation forecast source: {source}")


def load_inp_perfect_forecast_uncached(
    inp_path: str,
    *,
    horizon_min: int | None = None,
) -> PrecipitationForecast:
    """Load a perfect precipitation forecast from one SWMM INP file."""
    inp = Path(inp_path)
    sections = _parse_inp_sections(inp)
    options = _parse_options(sections.get("OPTIONS", ()))
    start_time = _parse_option_datetime(
        options,
        date_key="START_DATE",
        time_key="START_TIME",
        default_date="01/01/2000",
        default_time="00:00:00",
    )
    end_time = _parse_option_datetime(
        options,
        date_key="END_DATE",
        time_key="END_TIME",
        default_date=None,
        default_time="00:00:00",
    )
    if end_time is not None and horizon_min is not None:
        end_time = end_time + timedelta(minutes=int(horizon_min))
    gages = _parse_raingages(sections.get("RAINGAGES", ()))
    if not gages:
        return PrecipitationForecast((), ())
    timeseries_lines = sections.get("TIMESERIES", ())
    subcatchment_weights = _parse_subcatchment_gage_weights(sections.get("SUBCATCHMENTS", ()))
    weights: list[float] = []
    forecast_series: list[_RainIntervalSeries] = []
    for gage_name, gage in gages.items():
        series = _load_gage_series(
            inp,
            gage,
            timeseries_lines,
            default_date=start_time,
            start_time=start_time,
            end_time=end_time,
        )
        if series is None:
            continue
        forecast_series.append(series)
        weights.append(float(subcatchment_weights.get(gage_name, 1)))
    return PrecipitationForecast(tuple(forecast_series), tuple(weights))


@lru_cache(maxsize=64)
def load_inp_perfect_forecast(
    inp_path: str,
    *,
    horizon_min: int | None = None,
) -> PrecipitationForecast:
    """Load a cached perfect precipitation forecast from one stable SWMM INP file."""
    return load_inp_perfect_forecast_uncached(inp_path, horizon_min=horizon_min)


def _load_inp_rain_gage_series(
    inp_path: str,
    *,
    clip_to_event_window: bool = True,
    start_time_override: datetime | None = None,
    end_time_override: datetime | None = None,
) -> RainGageSeriesCollection:
    """Load all rain-gage interval series from one SWMM INP file."""
    inp = Path(inp_path)
    sections = _parse_inp_sections(inp)
    options = _parse_options(sections.get("OPTIONS", ()))
    start_time = (
        start_time_override
        if start_time_override is not None
        else _parse_option_datetime(
            options,
            date_key="START_DATE",
            time_key="START_TIME",
            default_date="01/01/2000",
            default_time="00:00:00",
        )
    )
    end_time = (
        end_time_override
        if end_time_override is not None
        else _parse_option_datetime(
            options,
            date_key="END_DATE",
            time_key="END_TIME",
            default_date=None,
            default_time="00:00:00",
        )
    )
    if not clip_to_event_window:
        start_time = None
        end_time = None
    gages = _parse_raingages(sections.get("RAINGAGES", ()))
    timeseries_lines = sections.get("TIMESERIES", ())
    series_by_name: dict[str, _RainIntervalSeries] = {}
    for gage_name, gage in gages.items():
        series = _load_gage_series(
            inp,
            gage,
            timeseries_lines,
            default_date=start_time,
            start_time=start_time,
            end_time=end_time,
        )
        series_by_name[gage_name] = series if series is not None else _empty_interval_series()
    return RainGageSeriesCollection(series_by_name)


def load_inp_rain_gage_series_uncached(
    inp_path: str,
    *,
    clip_to_event_window: bool = True,
) -> RainGageSeriesCollection:
    """Load uncached rain-gage interval series from one SWMM INP file."""
    return _load_inp_rain_gage_series(
        inp_path,
        clip_to_event_window=clip_to_event_window,
    )


@lru_cache(maxsize=128)
def load_inp_rain_gage_series(
    inp_path: str,
    *,
    clip_to_event_window: bool = True,
) -> RainGageSeriesCollection:
    """Load cached rain-gage interval series from one stable SWMM INP file."""
    return _load_inp_rain_gage_series(
        inp_path,
        clip_to_event_window=clip_to_event_window,
    )


@lru_cache(maxsize=512)
def load_inp_rain_gage_series_for_window(
    inp_path: str,
    *,
    window_start: str | None,
    window_end: str | None,
) -> RainGageSeriesCollection:
    """Load cached rain-gage series for one stable INP and event time window."""
    start_time = datetime.fromisoformat(window_start) if window_start else None
    end_time = datetime.fromisoformat(window_end) if window_end else None
    return _load_inp_rain_gage_series(
        inp_path,
        clip_to_event_window=True,
        start_time_override=start_time,
        end_time_override=end_time,
    )


@lru_cache(maxsize=64)
def load_csv_precipitation_forecast(
    csv_path: str,
    *,
    value_format: str = "intensity",
    timestamp_column: str = "timestamp",
    value_column: str = "rainfall_mm_per_hour",
) -> PrecipitationForecast:
    """Load an external precipitation forecast from a CSV file."""
    path = Path(csv_path)
    timestamps: list[datetime] = []
    values: list[float] = []
    with path.open("r", encoding="utf-8", newline="") as fp:
        reader = csv.DictReader(fp)
        if reader.fieldnames is None:
            raise ValueError(f"CSV precipitation forecast has no header: {path}")
        if timestamp_column not in reader.fieldnames:
            raise ValueError(f"Missing timestamp column '{timestamp_column}' in {path}")
        if value_column not in reader.fieldnames:
            fallback = "value"
            if fallback not in reader.fieldnames:
                raise ValueError(f"Missing value column '{value_column}' in {path}")
            value_column = fallback
        for row in reader:
            timestamp = str(row[timestamp_column]).strip()
            if not timestamp:
                continue
            timestamps.append(_parse_datetime_token(timestamp))
            values.append(float(row[value_column]))
    series = _build_interval_series(
        timestamps,
        values,
        data_format=value_format,
        interval_min=None,
        scf=1.0,
        timestamp_marks_interval_end=False,
    )
    return PrecipitationForecast((series,), (1.0,))


def _parse_inp_sections(inp_path: Path) -> dict[str, list[str]]:
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for raw_line in inp_path.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith(";;"):
            continue
        if stripped.startswith("[") and stripped.endswith("]"):
            current = stripped.strip("[]").upper()
            sections.setdefault(current, [])
            continue
        if current is None:
            continue
        sections[current].append(raw_line)
    return sections


def _parse_options(lines: Sequence[str]) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in lines:
        tokens = _split_swmm_line(line)
        if len(tokens) >= 2:
            values[tokens[0].upper()] = tokens[1]
    return values


def _parse_option_datetime(
    options: Mapping[str, str],
    *,
    date_key: str,
    time_key: str,
    default_date: str | None,
    default_time: str,
) -> datetime | None:
    date_value = options.get(date_key)
    if date_value is None:
        date_value = default_date
    if date_value is None:
        return None
    return _combine_date_time(date_value, options.get(time_key, default_time))


def _parse_raingages(lines: Sequence[str]) -> dict[str, _RainGage]:
    gages: dict[str, _RainGage] = {}
    for line in lines:
        tokens = _split_swmm_line(line)
        if len(tokens) < 6:
            continue
        source_type = tokens[4].upper()
        source_name = tokens[5]
        external_series_name = tokens[6] if source_type == "FILE" and len(tokens) >= 7 else None
        gages[tokens[0]] = _RainGage(
            name=tokens[0],
            data_format=tokens[1].upper(),
            interval_min=_parse_interval_min(tokens[2]),
            scf=float(tokens[3]),
            source_type=source_type,
            source_name=source_name,
            external_series_name=external_series_name,
        )
    return gages


def _parse_subcatchment_gage_weights(lines: Sequence[str]) -> dict[str, int]:
    weights: dict[str, int] = {}
    for line in lines:
        tokens = _split_swmm_line(line)
        if len(tokens) < 2:
            continue
        gage_name = tokens[1]
        weights[gage_name] = weights.get(gage_name, 0) + 1
    return weights


def _load_gage_series(
    inp_path: Path,
    gage: _RainGage,
    timeseries_lines: Sequence[str],
    *,
    default_date: datetime | None,
    start_time: datetime | None,
    end_time: datetime | None,
) -> _RainIntervalSeries | None:
    if gage.source_type == "TIMESERIES":
        file_path = _find_timeseries_file(timeseries_lines, gage.source_name, inp_path.parent)
        if file_path is not None:
            return _load_external_interval_series(
                file_path,
                data_format=gage.data_format,
                interval_min=gage.interval_min,
                scf=gage.scf,
                timestamp_marks_interval_end=gage.data_format == "VOLUME",
                default_date=default_date,
                start_time=start_time,
                end_time=end_time,
                external_series_name=gage.external_series_name,
            )
        else:
            timestamps, values = _parse_inline_timeseries(
                timeseries_lines,
                gage.source_name,
                default_date=default_date,
                start_time=start_time,
                end_time=end_time,
            )
    elif gage.source_type == "FILE":
        file_path = _resolve_path(inp_path.parent, gage.source_name)
        return _load_external_interval_series(
            file_path,
            data_format=gage.data_format,
            interval_min=gage.interval_min,
            scf=gage.scf,
            timestamp_marks_interval_end=gage.data_format == "VOLUME",
            default_date=default_date,
            start_time=start_time,
            end_time=end_time,
            external_series_name=gage.external_series_name,
        )
    else:
        return None
    if not timestamps:
        return None
    return _build_interval_series(
        timestamps,
        values,
        data_format=gage.data_format,
        interval_min=gage.interval_min,
        scf=gage.scf,
        timestamp_marks_interval_end=gage.data_format == "VOLUME",
    )


def _load_external_interval_series(
    path: Path,
    *,
    data_format: str,
    interval_min: int | None,
    scf: float,
    timestamp_marks_interval_end: bool,
    default_date: datetime | None,
    start_time: datetime | None,
    end_time: datetime | None,
    external_series_name: str | None = None,
) -> _RainIntervalSeries | None:
    resolved_path = str(path.resolve())
    duration = timedelta(minutes=int(interval_min or 5))
    uses_default_date = _external_timeseries_first_row_uses_default_date(resolved_path)
    if uses_default_date:
        parse_start = start_time - duration if start_time is not None else None
        default_date_key = (
            default_date.strftime("%m/%d/%Y")
            if default_date is not None
            else _EPOCH.strftime("%m/%d/%Y")
        )
    else:
        parse_start = None
        default_date_key = None
    parse_end = end_time + duration if end_time is not None else None
    return _load_external_interval_series_cached(
        resolved_path,
        data_format,
        interval_min,
        float(scf),
        bool(timestamp_marks_interval_end),
        default_date_key,
        _datetime_cache_key(parse_start),
        _datetime_cache_key(parse_end),
        external_series_name,
    )


@lru_cache(maxsize=128)
def _load_external_interval_series_cached(
    path: str,
    data_format: str,
    interval_min: int | None,
    scf: float,
    timestamp_marks_interval_end: bool,
    default_date_key: str | None,
    start_time_key: str | None,
    end_time_key: str | None,
    external_series_name: str | None,
) -> _RainIntervalSeries | None:
    default_date = _parse_date(default_date_key) if default_date_key is not None else _EPOCH
    start_time = _parse_datetime_cache_key(start_time_key)
    end_time = _parse_datetime_cache_key(end_time_key)
    timestamps, values = _parse_external_timeseries_file(
        Path(path),
        default_date=default_date,
        start_time=start_time,
        end_time=end_time,
        external_series_name=external_series_name,
    )
    if not timestamps:
        return None
    return _build_interval_series(
        timestamps,
        values,
        data_format=data_format,
        interval_min=interval_min,
        scf=scf,
        timestamp_marks_interval_end=timestamp_marks_interval_end,
    )


@lru_cache(maxsize=128)
def _external_timeseries_first_row_uses_default_date(path: str) -> bool:
    """Return whether the file's first data row omits an explicit date."""
    with Path(path).open("r", encoding="utf-8") as fp:
        for line in fp:
            tokens = _split_external_timeseries_line(line)
            if tokens:
                return not (
                    _tokens_use_explicit_datetime(tokens)
                    or _tokens_use_explicit_split_datetime(tokens)
                    or _tokens_use_explicit_datetime(tokens[1:])
                    or _tokens_use_explicit_split_datetime(tokens[1:])
                )
    return False


def _tokens_use_explicit_datetime(tokens: Sequence[str]) -> bool:
    return len(tokens) >= 3 and _looks_like_date(tokens[0])


def _tokens_use_explicit_split_datetime(tokens: Sequence[str]) -> bool:
    if len(tokens) < 6:
        return False
    try:
        int(tokens[0])
        int(tokens[1])
        int(tokens[2])
        int(tokens[3])
        int(tokens[4])
    except ValueError:
        return False
    return True


def _find_timeseries_file(
    lines: Sequence[str],
    name: str,
    base_dir: Path,
) -> Path | None:
    for line in lines:
        tokens = _split_swmm_line(line)
        if len(tokens) >= 3 and tokens[0] == name and tokens[1].upper() == "FILE":
            return _resolve_path(base_dir, tokens[2])
    return None


def _parse_inline_timeseries(
    lines: Sequence[str],
    name: str,
    *,
    default_date: datetime,
    start_time: datetime | None,
    end_time: datetime | None,
) -> tuple[list[datetime], list[float]]:
    timestamps: list[datetime] = []
    values: list[float] = []
    for line in lines:
        tokens = _split_swmm_line(line)
        if not tokens or tokens[0] != name or "FILE" in {token.upper() for token in tokens}:
            continue
        timestamp, value = _parse_timeseries_tokens(tokens[1:], default_date=default_date)
        if not _timestamp_in_window(timestamp, start_time=start_time, end_time=end_time):
            continue
        timestamps.append(timestamp)
        values.append(value)
    return timestamps, values


def _parse_external_timeseries_file(
    path: Path,
    *,
    default_date: datetime,
    start_time: datetime | None = None,
    end_time: datetime | None = None,
    external_series_name: str | None = None,
) -> tuple[list[datetime], list[float]]:
    timestamps: list[datetime] = []
    values: list[float] = []
    with path.open("r", encoding="utf-8") as fp:
        for line in fp:
            tokens = _split_external_timeseries_line(line)
            if not tokens:
                continue
            if external_series_name is not None and tokens and tokens[0] != external_series_name:
                continue
            timestamp, value_index = _parse_timeseries_timestamp(tokens, default_date=default_date)
            if start_time is not None and timestamp < start_time:
                continue
            if end_time is not None and timestamp > end_time:
                break
            value = float(tokens[value_index])
            timestamps.append(timestamp)
            values.append(value)
    return timestamps, values


def _parse_timeseries_tokens(
    tokens: Sequence[str],
    *,
    default_date: datetime,
) -> tuple[datetime, float]:
    timestamp, value_index = _parse_timeseries_timestamp(tokens, default_date=default_date)
    if len(tokens) > value_index:
        return timestamp, float(tokens[value_index])
    raise ValueError(f"Invalid SWMM timeseries row: {tokens!r}")


def _parse_timeseries_timestamp(
    tokens: Sequence[str],
    *,
    default_date: datetime,
) -> tuple[datetime, int]:
    if len(tokens) >= 3 and _looks_like_date(tokens[0]):
        return _combine_date_time(tokens[0], tokens[1]), 2
    if len(tokens) >= 6 and _tokens_use_explicit_split_datetime(tokens):
        return _combine_split_date_time(tokens[0], tokens[1], tokens[2], tokens[3], tokens[4]), 5
    if len(tokens) >= 7 and _tokens_use_explicit_split_datetime(tokens[1:]):
        return _combine_split_date_time(tokens[1], tokens[2], tokens[3], tokens[4], tokens[5]), 6
    if len(tokens) >= 2:
        return _combine_date_time(default_date.strftime("%m/%d/%Y"), tokens[0]), 1
    raise ValueError(f"Invalid SWMM timeseries row: {tokens!r}")


def _timestamp_in_window(
    timestamp: datetime,
    *,
    start_time: datetime | None,
    end_time: datetime | None,
) -> bool:
    if start_time is not None and timestamp < start_time:
        return False
    if end_time is not None and timestamp > end_time:
        return False
    return True


def _build_interval_series(
    timestamps: Sequence[datetime],
    values: Sequence[float],
    *,
    data_format: str,
    interval_min: int | None,
    scf: float,
    timestamp_marks_interval_end: bool,
) -> _RainIntervalSeries:
    if len(timestamps) != len(values):
        raise ValueError("Forecast timestamps and values must have matching lengths.")
    if not timestamps:
        return _RainIntervalSeries(np.asarray([]), np.asarray([]), np.asarray([]))
    ordered = sorted(zip(timestamps, values), key=lambda item: item[0])
    sorted_times = [item[0] for item in ordered]
    sorted_values = [float(item[1]) * float(scf) for item in ordered]
    inferred_interval_min = interval_min or _infer_interval_min(sorted_times)
    duration_s = float(inferred_interval_min) * 60.0
    starts: list[float] = []
    ends: list[float] = []
    rates: list[float] = []
    for timestamp, value in zip(sorted_times, sorted_values):
        timestamp_s = _seconds(timestamp)
        if timestamp_marks_interval_end:
            start_s = timestamp_s - duration_s
            end_s = timestamp_s
        else:
            start_s = timestamp_s
            end_s = timestamp_s + duration_s
        if data_format.upper() == "VOLUME":
            depth_mm = value
        else:
            depth_mm = value * duration_s / 3600.0
        starts.append(start_s)
        ends.append(end_s)
        rates.append(depth_mm / duration_s if duration_s > 0.0 else 0.0)
    return _RainIntervalSeries(
        starts_s=np.asarray(starts, dtype=float),
        ends_s=np.asarray(ends, dtype=float),
        rates_mm_per_s=np.asarray(rates, dtype=float),
    )


def _split_swmm_line(line: str) -> list[str]:
    stripped = line.strip()
    if not stripped or stripped.startswith(";"):
        return []
    lexer = shlex.shlex(stripped, posix=True)
    lexer.whitespace_split = True
    lexer.commenters = ";"
    return list(lexer)


def _split_external_timeseries_line(line: str) -> list[str]:
    stripped = line.split(";", 1)[0].strip()
    if not stripped:
        return []
    return stripped.split()


def _resolve_path(base_dir: Path, value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return (base_dir / path).resolve()


def _parse_interval_min(value: str) -> int:
    pieces = value.split(":")
    if len(pieces) == 2:
        hours, minutes = pieces
        return int(hours) * 60 + int(minutes)
    if len(pieces) == 3:
        hours, minutes, seconds = pieces
        return int(hours) * 60 + int(minutes) + int(round(int(seconds) / 60.0))
    return int(float(value))


def _infer_interval_min(timestamps: Sequence[datetime]) -> int:
    if len(timestamps) < 2:
        return 5
    deltas = [
        int(round((later - earlier).total_seconds() / 60.0))
        for earlier, later in zip(timestamps, timestamps[1:])
        if later > earlier
    ]
    if not deltas:
        return 5
    return max(1, min(deltas))


def _looks_like_date(value: str) -> bool:
    return "/" in value or "-" in value or "." in value


def _parse_date(value: str) -> datetime:
    for fmt in ("%m/%d/%Y", "%Y-%m-%d", "%d.%m.%Y", "%m-%d-%Y"):
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue
    raise ValueError(f"Unsupported date format: {value}")


def _combine_date_time(date_value: str, time_value: str) -> datetime:
    date = _parse_date(date_value)
    pieces = time_value.split(":")
    if len(pieces) == 2:
        hours, minutes = pieces
        seconds = 0
    elif len(pieces) == 3:
        hours, minutes, seconds = pieces
    else:
        raise ValueError(f"Unsupported time format: {time_value}")
    return date + timedelta(hours=int(hours), minutes=int(minutes), seconds=int(seconds))


def _combine_split_date_time(
    year_value: str,
    month_value: str,
    day_value: str,
    hour_value: str,
    minute_value: str,
) -> datetime:
    return datetime(
        year=int(year_value),
        month=int(month_value),
        day=int(day_value),
        hour=int(hour_value),
        minute=int(minute_value),
    )


def _parse_datetime_token(value: str) -> datetime:
    for fmt in (
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%m/%d/%Y %H:%M:%S",
        "%m/%d/%Y %H:%M",
        "%d.%m.%Y %H:%M:%S",
        "%d.%m.%Y %H:%M",
    ):
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue
    return datetime.fromisoformat(value)


def _datetime_cache_key(value: datetime | None) -> str | None:
    return value.isoformat(sep=" ") if value is not None else None


def _parse_datetime_cache_key(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value is not None else None


def _seconds(value: datetime) -> float:
    return float((value.replace(tzinfo=None) - _EPOCH).total_seconds())


def _datetime_from_seconds(value: float) -> datetime:
    return _EPOCH + timedelta(seconds=float(value))
