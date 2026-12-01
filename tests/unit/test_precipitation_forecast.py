from __future__ import annotations

"""Unit tests for precipitation forecast sources."""

from datetime import datetime
from pathlib import Path

from swmm_pilot.env.support.precipitation_sources import (
    build_precipitation_forecast,
    load_csv_precipitation_forecast,
    load_inp_perfect_forecast,
    load_inp_rain_gage_series,
)


def _write_minimal_inp(
    path: Path,
    timeseries_body: str,
    *,
    start_date: str = "01/01/2000",
    end_date: str | None = None,
    end_time: str = "00:00:00",
) -> None:
    option_lines = [
        "[OPTIONS]",
        f"START_DATE {start_date}",
        "START_TIME 00:00:00",
    ]
    if end_date is not None:
        option_lines.extend(
            [
                f"END_DATE {end_date}",
                f"END_TIME {end_time}",
            ]
        )
    path.write_text(
        "\n".join(
            option_lines
            + [
                "",
                "[RAINGAGES]",
                "RG1 VOLUME 0:05 1.0 TIMESERIES RAIN1",
                "",
                "[SUBCATCHMENTS]",
                "S1 RG1 J1 1.0 100 100 1.0 0",
                "",
                "[TIMESERIES]",
                timeseries_body,
                "",
            ]
        ),
        encoding="utf-8",
    )


def test_inp_perfect_forecast_reads_inline_volume_timeseries(tmp_path: Path) -> None:
    # Perfect forecasts should integrate the event rainfall declared in the INP.
    inp_path = tmp_path / "event.inp"
    _write_minimal_inp(
        inp_path,
        "\n".join(
            [
                "RAIN1 01/01/2000 00:05 1.0",
                "RAIN1 01/01/2000 00:10 2.0",
                "RAIN1 01/01/2000 00:15 3.0",
            ]
        ),
    )

    forecast = load_inp_perfect_forecast(str(inp_path.resolve()))

    assert forecast.depth_mm(datetime(2000, 1, 1, 0, 0), 15) == 6.0


def test_inp_perfect_forecast_reads_external_file_timeseries(tmp_path: Path) -> None:
    # INP TIMESERIES FILE references should resolve relative to the INP path.
    rain_path = tmp_path / "rain.dat"
    rain_path.write_text(
        "\n".join(
            [
                "01/01/2000 00:05:00 1.0",
                "01/01/2000 00:10:00 2.0",
            ]
        ),
        encoding="utf-8",
    )
    inp_path = tmp_path / "event.inp"
    _write_minimal_inp(inp_path, 'RAIN1 FILE "rain.dat"')

    forecast = build_precipitation_forecast(
        {"source": "inp_perfect"},
        inp_path=str(inp_path.resolve()),
    )

    assert forecast is not None
    assert forecast.depth_mm(datetime(2000, 1, 1, 0, 0), 10) == 3.0


def test_inp_perfect_forecast_reuses_explicit_external_file_series(tmp_path: Path) -> None:
    # Event-materialized INPs often point to the same dated rainfall file.
    rain_path = tmp_path / "rain.dat"
    rain_path.write_text(
        "\n".join(
            [
                "01/01/2000 00:05:00 1.0",
                "01/01/2000 00:10:00 2.0",
            ]
        ),
        encoding="utf-8",
    )
    first_inp = tmp_path / "first.inp"
    second_inp = tmp_path / "second.inp"
    _write_minimal_inp(first_inp, 'RAIN1 FILE "rain.dat"', start_date="01/01/2000")
    _write_minimal_inp(second_inp, 'RAIN1 FILE "rain.dat"', start_date="01/02/2000")

    first = load_inp_perfect_forecast(str(first_inp.resolve()))
    second = load_inp_perfect_forecast(str(second_inp.resolve()))

    assert first.series[0] is second.series[0]
    assert first.depth_mm(datetime(2000, 1, 1, 0, 0), 10) == 3.0


def test_inp_perfect_forecast_keeps_time_only_external_series_event_dated(
    tmp_path: Path,
) -> None:
    # Time-only rainfall files need the INP start date and must not share the dated series.
    rain_path = tmp_path / "rain.dat"
    rain_path.write_text(
        "\n".join(
            [
                "00:05:00 1.0",
                "00:10:00 2.0",
            ]
        ),
        encoding="utf-8",
    )
    first_inp = tmp_path / "first.inp"
    second_inp = tmp_path / "second.inp"
    _write_minimal_inp(first_inp, 'RAIN1 FILE "rain.dat"', start_date="01/01/2000")
    _write_minimal_inp(second_inp, 'RAIN1 FILE "rain.dat"', start_date="01/02/2000")

    first = load_inp_perfect_forecast(str(first_inp.resolve()))
    second = load_inp_perfect_forecast(str(second_inp.resolve()))

    assert first.series[0] is not second.series[0]
    assert first.depth_mm(datetime(2000, 1, 1, 0, 0), 10) == 3.0
    assert second.depth_mm(datetime(2000, 1, 2, 0, 0), 10) == 3.0
    assert second.depth_mm(datetime(2000, 1, 1, 0, 0), 10) == 0.0


def test_inp_perfect_forecast_limits_external_file_to_event_horizon(tmp_path: Path) -> None:
    # Large rainfall files should only be parsed through the requested event horizon.
    rain_path = tmp_path / "rain.dat"
    rain_path.write_text(
        "\n".join(
            [
                "01/01/2000 00:05:00 1.0",
                "01/01/2000 00:10:00 2.0",
                "01/01/2000 02:00:00 not-needed",
            ]
        ),
        encoding="utf-8",
    )
    inp_path = tmp_path / "event.inp"
    _write_minimal_inp(
        inp_path,
        'RAIN1 FILE "rain.dat"',
        start_date="01/01/2000",
        end_date="01/01/2000",
        end_time="00:10:00",
    )

    forecast = load_inp_perfect_forecast(str(inp_path.resolve()), horizon_min=10)

    assert forecast.depth_mm(datetime(2000, 1, 1, 0, 0), 10) == 3.0


def test_csv_forecast_is_independent_from_simulation_input(tmp_path: Path) -> None:
    # External forecasts are controller-visible data and do not modify the SWMM forcing.
    csv_path = tmp_path / "forecast.csv"
    csv_path.write_text(
        "\n".join(
            [
                "timestamp,rainfall_mm_per_hour",
                "2000-01-01 00:00:00,0.0",
                "2000-01-01 00:05:00,12.0",
                "2000-01-01 00:10:00,24.0",
            ]
        ),
        encoding="utf-8",
    )

    forecast = load_csv_precipitation_forecast(str(csv_path.resolve()))

    assert forecast.depth_mm(datetime(2000, 1, 1, 0, 0), 15) == 3.0


def test_load_inp_rain_gage_series_exposes_instantaneous_gage_rate(tmp_path: Path) -> None:
    inp_path = tmp_path / "event.inp"
    _write_minimal_inp(
        inp_path,
        "\n".join(
            [
                "RAIN1 01/01/2000 00:05 1.0",
                "RAIN1 01/01/2000 00:10 2.0",
            ]
        ),
    )

    rain_gages = load_inp_rain_gage_series(str(inp_path.resolve()))

    assert rain_gages.gage_names() == ("RG1",)
    assert rain_gages.rate_mm_per_hour("RG1", datetime(2000, 1, 1, 0, 2, 30)) == 12.0
    assert rain_gages.rate_mm_per_hour("RG1", datetime(2000, 1, 1, 0, 7, 30)) == 24.0


def test_load_inp_rain_gage_series_exposes_past_depth_by_gage(tmp_path: Path) -> None:
    inp_path = tmp_path / "event.inp"
    _write_minimal_inp(
        inp_path,
        "\n".join(
            [
                "RAIN1 01/01/2000 00:05 1.0",
                "RAIN1 01/01/2000 00:10 2.0",
                "RAIN1 01/01/2000 00:15 3.0",
            ]
        ),
    )

    rain_gages = load_inp_rain_gage_series(str(inp_path.resolve()))

    assert rain_gages.past_depth_mm("RG1", datetime(2000, 1, 1, 0, 15, 0), 15) == 6.0
    assert rain_gages.past_depth_mm("RG1", datetime(2000, 1, 1, 0, 15, 0), 5) == 3.0
