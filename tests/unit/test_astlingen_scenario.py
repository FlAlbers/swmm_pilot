"""Unit tests for public Astlingen scenario helpers."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from swmm_pilot import signal
from swmm_pilot.scenario_tools import (
    CatalogEventSelection,
    EventCatalogBuildSpec,
    PreparedCatalogCrossValidationFold,
    RainfallEventCatalogEntry,
    build_event_catalog_entries,
    load_event_catalog,
    prepare_catalog_cross_validation_folds,
    prepare_catalog_event_split,
    prepare_catalog_events,
    select_event_catalog_entries,
    select_scenario_events_from_catalog,
    write_event_catalog,
)
from swmm_pilot.scenario_tools import catalog as catalog_module
from swmm_pilot.scenario_tools.events import (
    ScenarioEvent,
    build_event_specs,
    build_event_specs_from_events,
    build_scenario_events_from_inp,
)
from swmm_pilot.scenarios import astlingen as astlingen_module
from swmm_pilot.scenarios.astlingen_assets import AstlingenAssetBundle
from swmm_pilot.scenarios.astlingen_multi_agent import build_astlingen_multi_agent_scenario
from swmm_pilot.scenarios.astlingen import (
    ASTLINGEN_CONTROL_SPECS,
    ASTLINGEN_EVENT_CATALOG_RELATIVE_PATH,
    ASTLINGEN_RAIN_GAGE_IDS,
    build_astlingen_scenario,
    resolve_astlingen_runtime_input_with_controls,
)

ASTLINGEN_CONTROL_SPECS_BY_NAME = {
    target.target_name: tuple(target.discrete_values or ())
    for target in ASTLINGEN_CONTROL_SPECS
}


def _write_base_input(root: Path) -> Path:
    base_input = root / "tests" / "data" / "astlingen" / "Astlingen_SWMM.inp"
    base_input.parent.mkdir(parents=True)
    base_input.write_text("[OPTIONS]\n", encoding="utf-8")
    return base_input.resolve()


def _catalog_entry(
    *,
    event_id: str,
    year: int,
    month: int,
    day: int,
    duration_hours: float = 2.0,
    avg_depth_mm: float = 1.0,
    peak_intensity_mm_per_hour: float = 1.0,
) -> RainfallEventCatalogEntry:
    start = datetime(year, month, day, 1, 0, 0)
    end = start + timedelta(hours=float(duration_hours))
    return RainfallEventCatalogEntry(
        event_id=event_id,
        year=year,
        month=month,
        day=day,
        rain_start=start,
        rain_end=end,
        duration_hours=float(duration_hours),
        avg_depth_mm=avg_depth_mm,
        peak_intensity_mm_per_hour=peak_intensity_mm_per_hour,
        gage_depths_mm={"RG1": avg_depth_mm},
        gage_peak_intensity_mm_per_hour={"RG1": peak_intensity_mm_per_hour},
    )


def test_ensure_astlingen_input_file_uses_repo_default_tutorial_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path / "repo_root"
    expected_root = repo_root / "data" / "tutorial" / "astlingen"
    expected_input = expected_root / "Astlingen_SWMM.inp"
    observed: dict[str, Path] = {}

    def _fake_ensure_assets(*, target_dir: str | Path, overwrite: bool = False, timeout_s: float = 60.0):
        del overwrite, timeout_s
        observed["target_dir"] = Path(target_dir).resolve()
        return AstlingenAssetBundle(
            root_dir=observed["target_dir"],
            input_file=expected_input,
            rain_files=(),
            control_rules_file=observed["target_dir"] / "EFD_Control.txt",
            readme_file=observed["target_dir"] / "Readme.txt",
            backdrop_image=observed["target_dir"] / "astingen.jpg",
        )

    monkeypatch.setattr(astlingen_module, "_default_repo_root", lambda: repo_root)
    monkeypatch.setattr(astlingen_module, "ensure_astlingen_assets", _fake_ensure_assets)

    resolved = astlingen_module.ensure_astlingen_input_file(shared_root=tmp_path / "runs")

    assert observed["target_dir"] == expected_root.resolve()
    assert resolved == expected_input.resolve()


def test_resolve_catalog_path_falls_back_to_repo_root_when_shared_root_candidate_is_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path / "repo_root"
    shared_root = tmp_path / "shared_root" / "runs"
    repo_catalog = repo_root / ASTLINGEN_EVENT_CATALOG_RELATIVE_PATH
    repo_catalog.parent.mkdir(parents=True)
    repo_catalog.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(catalog_module, "_default_repo_root", lambda: repo_root)

    resolved = catalog_module.resolve_catalog_path(
        shared_root=shared_root,
        catalog_path=None,
        default_catalog_path=ASTLINGEN_EVENT_CATALOG_RELATIVE_PATH,
    )

    assert resolved == repo_catalog.resolve()


def test_build_astlingen_scenario_accepts_explicit_event_lists(tmp_path: Path) -> None:
    base_input = _write_base_input(tmp_path)
    train_events = build_event_specs(
        ("04.10.2000",),
        prefix="train",
        base_input_file=base_input,
        event_duration_days=2,
    )
    eval_events = build_event_specs(
        ("19.10.2000",),
        prefix="eval",
        base_input_file=base_input,
        event_duration_days=2,
    )

    scenario = build_astlingen_scenario(
        shared_root=tmp_path,
        base_input_file=base_input,
        train_events=train_events,
        eval_events=eval_events,
        control_interval_sec=300,
    )

    assert scenario.base_input_file != base_input
    assert scenario.base_input_file.name == "Astlingen_SWMM_agent_control.inp"
    assert scenario.metadata["base_input_file"] == str(scenario.base_input_file)
    assert scenario.metadata["source_input_file"] == str(base_input)
    assert len(scenario.train_events) == 1
    assert len(scenario.eval_events) == 1
    assert scenario.metadata["train_event_ids"] == ("train_20001004_0000_000",)
    assert scenario.metadata["eval_event_ids"] == ("eval_20001019_0000_000",)
    assert scenario.build_env_config()["inp_path"] == str(scenario.base_input_file)
    assert scenario.reward_fn is None


def test_resolve_astlingen_runtime_input_with_controls_replaces_control_section(
    tmp_path: Path,
) -> None:
    base_input = tmp_path / "tests" / "data" / "astlingen" / "Astlingen_SWMM.inp"
    base_input.parent.mkdir(parents=True, exist_ok=True)
    base_input.write_text(
        "\n".join(
            [
                "[TITLE]",
                "Demo",
                "",
                "[CONTROLS]",
                "RULE BC",
                "THEN ORIFICE V2 SETTING = 0.2366",
                "",
                "[REPORT]",
                "NODES ALL",
                "",
            ]
        ),
        encoding="utf-8",
    )
    control_rules = tmp_path / "EFD_Control.txt"
    control_rules.write_text(
        "\n".join(
            [
                "RULE EFD",
                "THEN ORIFICE V2 SETTING = 1.0",
                "PRIORITY 5",
            ]
        ),
        encoding="utf-8",
    )

    resolved = resolve_astlingen_runtime_input_with_controls(
        shared_root=tmp_path,
        control_rules_file=control_rules,
        base_input_file=base_input,
        variant_name="efd_control",
    )

    rendered = resolved.read_text(encoding="utf-8")
    assert resolved.name == "Astlingen_SWMM_efd_control.inp"
    assert "RULE EFD" in rendered
    assert "THEN ORIFICE V2 SETTING = 1.0" in rendered
    assert "RULE BC" not in rendered
    assert "[REPORT]" in rendered


def test_select_event_catalog_entries_caps_with_random_sampling_by_default() -> None:
    entries = (
        _catalog_entry(event_id="event_0", year=2000, month=1, day=1),
        _catalog_entry(event_id="event_1", year=2000, month=1, day=2),
        _catalog_entry(event_id="event_2", year=2000, month=1, day=3),
        _catalog_entry(event_id="event_3", year=2000, month=1, day=4),
        _catalog_entry(event_id="event_4", year=2000, month=1, day=5),
    )
    selection = CatalogEventSelection(
        years=(2000,),
        sample_count=2,
        event_split_seed=7,
    )

    selected = select_event_catalog_entries(entries, selection=selection)

    assert [entry.event_id for entry in selected] == ["event_1", "event_2"]


def test_select_event_catalog_entries_supports_chronological_cap_override() -> None:
    entries = (
        _catalog_entry(event_id="event_0", year=2000, month=1, day=1),
        _catalog_entry(event_id="event_1", year=2000, month=1, day=2),
        _catalog_entry(event_id="event_2", year=2000, month=1, day=3),
        _catalog_entry(event_id="event_3", year=2000, month=1, day=4),
        _catalog_entry(event_id="event_4", year=2000, month=1, day=5),
    )
    selection = CatalogEventSelection(
        years=(2000,),
        sample_count=2,
        sampling_mode="chronological",
        event_split_seed=7,
    )

    selected = select_event_catalog_entries(entries, selection=selection)

    assert [entry.event_id for entry in selected] == ["event_0", "event_1"]


def test_select_event_catalog_entries_filters_by_duration_hours() -> None:
    entries = (
        _catalog_entry(event_id="event_short", year=2000, month=1, day=1, duration_hours=6.0),
        _catalog_entry(event_id="event_day", year=2000, month=1, day=2, duration_hours=24.0),
        _catalog_entry(event_id="event_long", year=2000, month=1, day=3, duration_hours=30.0),
    )
    selection = CatalogEventSelection(
        years=(2000,),
        max_duration_hours=24.0,
    )

    selected = select_event_catalog_entries(entries, selection=selection)

    assert [entry.event_id for entry in selected] == ["event_short", "event_day"]


def test_build_astlingen_scenario_supports_explicit_scenario_events(tmp_path: Path) -> None:
    base_input = _write_base_input(tmp_path)
    train_events = build_event_specs_from_events(
        (
            ScenarioEvent(
                event_id="storm_0",
                start=datetime(2000, 10, 4, 8, 0, 0),
                end=datetime(2000, 10, 4, 10, 0, 0),
                lead_hours=6.0,
                tail_hours=12.0,
            ),
        ),
        prefix="train",
        base_input_file=base_input,
    )

    scenario = build_astlingen_scenario(
        shared_root=tmp_path,
        base_input_file=base_input,
        train_events=train_events,
        control_interval_sec=3600,
    )

    assert scenario.train_events[0].overrides["options"]["START_TIME"] == "02:00:00"
    assert scenario.train_events[0].overrides["options"]["END_TIME"] == "22:00:00"


def test_build_astlingen_scenario_rejects_default_reward_when_cso_metric_is_missing(
    tmp_path: Path,
) -> None:
    base_input = _write_base_input(tmp_path)
    train_events = build_event_specs(
        ("04.10.2000",),
        prefix="train",
        base_input_file=base_input,
        event_duration_days=2,
    )

    try:
        build_astlingen_scenario(
            shared_root=tmp_path,
            base_input_file=base_input,
            train_events=train_events,
            metrics=(
                signal.compose(
                    name="flood_volume",
                    signals=(signal.system().routing_stats("flooding"),),
                    input_temporal="cumulative",
                    time_transform="delta",
                    aggregation="sum",
                    negative_handling="clamp_zero",
                ),
            ),
            metric_reward=None,
        )
    except ValueError as exc:
        assert "cso_volume" in str(exc)
    else:
        raise AssertionError("Expected ValueError when Astlingen default metric reward has no cso_volume metric")


def test_build_astlingen_multi_agent_scenario_creates_agent_specs(tmp_path: Path) -> None:
    base_input = _write_base_input(tmp_path)
    train_events = build_event_specs(
        ("04.10.2000",),
        prefix="train",
        base_input_file=base_input,
        event_duration_days=2,
    )

    scenario = build_astlingen_multi_agent_scenario(
        shared_root=tmp_path,
        base_input_file=base_input,
        train_events=train_events,
    )

    env_config = scenario.build_env_config()
    assert scenario.base_input_file != base_input
    assert scenario.base_input_file.name == "Astlingen_SWMM_agent_control.inp"
    assert scenario.metadata["base_input_file"] == str(scenario.base_input_file)
    assert scenario.metadata["source_input_file"] == str(base_input)
    assert env_config["inp_path"] == str(scenario.base_input_file)
    assert set(scenario.metadata["agent_ids"]) == {
        "agent_v2",
        "agent_v3",
        "agent_v4",
        "agent_v6",
    }
    assert len(env_config["agent_specs"]) == len(ASTLINGEN_CONTROL_SPECS)
    assert tuple(env_config["cso_node_ids"]) == tuple(scenario.metadata["cso_node_ids"])
    for agent_spec in env_config["agent_specs"]:
        assert len(agent_spec.control_specs) == 1
        target = agent_spec.control_specs[0]
        assert tuple(target.discrete_values) == tuple(
            ASTLINGEN_CONTROL_SPECS_BY_NAME[target.target_name]
        )
    assert scenario.metadata["reward_mode"] == "shared team reward copied to every agent"


def test_build_scenario_events_from_inp_groups_rainfall_intervals_into_events(tmp_path: Path) -> None:
    base_input = tmp_path / "tests" / "data" / "astlingen" / "Astlingen_SWMM.inp"
    rain_path = base_input.parent / "rain.dat"
    base_input.parent.mkdir(parents=True)
    rain_path.write_text(
        "\n".join(
            [
                "01/01/2000 00:05:00 1.0",
                "01/01/2000 00:10:00 0.0",
                "01/01/2000 01:00:00 2.0",
                "01/01/2000 10:00:00 3.0",
            ]
        ),
        encoding="utf-8",
    )
    base_input.write_text(
        "\n".join(
            [
                "[OPTIONS]",
                "START_DATE 01/01/2000",
                "START_TIME 00:00:00",
                "END_DATE 01/02/2000",
                "END_TIME 00:00:00",
                "",
                "[RAINGAGES]",
                "RG1 VOLUME 0:05 1.0 TIMESERIES RAIN1",
                "",
                "[TIMESERIES]",
                'RAIN1 FILE "rain.dat"',
            ]
        ),
        encoding="utf-8",
    )

    events = build_scenario_events_from_inp(
        base_input_file=base_input,
        year=2000,
        interevent_dry_hours=6.0,
        lead_hours=6.0,
        tail_hours=12.0,
    )

    assert len(events) == 2
    assert events[0].start == datetime(2000, 1, 1, 0, 0, 0)
    assert events[0].end == datetime(2000, 1, 1, 1, 0, 0)
    assert events[0].lead_hours == 6.0
    assert events[0].tail_hours == 12.0
    assert events[1].start == datetime(2000, 1, 1, 9, 55, 0)


def test_load_select_and_prepare_catalog_events(tmp_path: Path) -> None:
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(
        json.dumps(
            {
                "catalog_years": [2000, 2001],
                "default_simulation_lead_hours": 6.0,
                "default_simulation_tail_hours": 12.0,
                "events": [
                    {
                        "event_id": "astlingen_20000508_0100",
                        "year": 2000,
                        "month": 5,
                        "day": 8,
                        "rain_start": "2000-05-08T01:00:00",
                        "rain_end": "2000-05-08T03:00:00",
                        "duration_hours": 2.0,
                        "avg_depth_mm": 1.0,
                        "peak_intensity_mm_per_hour": 3.0,
                        "gage_depths_mm": {"RG1": 2.0, "RG2": 2.0},
                        "gage_peak_intensity_mm_per_hour": {"RG1": 3.0, "RG2": 2.0},
                    },
                    {
                        "event_id": "astlingen_20010601_0100",
                        "year": 2001,
                        "month": 6,
                        "day": 1,
                        "rain_start": "2001-06-01T01:00:00",
                        "rain_end": "2001-06-01T03:00:00",
                        "duration_hours": 2.0,
                        "avg_depth_mm": 2.0,
                        "peak_intensity_mm_per_hour": 6.0,
                        "gage_depths_mm": {"RG1": 8.0},
                        "gage_peak_intensity_mm_per_hour": {"RG1": 6.0},
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    base_input = _write_base_input(tmp_path)
    selection = CatalogEventSelection(
        catalog_path=catalog_path,
        years=(2000,),
        min_avg_depth_mm=0.5,
        max_peak_intensity_mm_per_hour=4.0,
        simulation_lead_hours=4.0,
        simulation_tail_hours=18.0,
        validation_split_fraction=0.0,
    )

    entries = load_event_catalog(catalog_path)
    selected = select_event_catalog_entries(
        entries,
        selection=selection,
    )
    scenario_events = select_scenario_events_from_catalog(
        entries,
        selection=selection,
        simulation_lead_hours=4.0,
        simulation_tail_hours=18.0,
    )
    train_events, eval_events, metadata = prepare_catalog_events(
        shared_root=tmp_path,
        selection=selection,
        base_input_file=base_input,
        default_catalog_path=ASTLINGEN_EVENT_CATALOG_RELATIVE_PATH,
    )

    assert len(entries) == 2
    assert isinstance(entries[0], RainfallEventCatalogEntry)
    assert [entry.event_id for entry in selected] == ["astlingen_20000508_0100"]
    assert [event.event_id for event in scenario_events] == ["astlingen_20000508_0100"]
    assert scenario_events[0].lead_hours == 4.0
    assert scenario_events[0].tail_hours == 18.0
    assert metadata["catalog_years"] == (2000, 2001)
    assert metadata["selected_event_ids"] == ("astlingen_20000508_0100",)
    assert metadata["catalog_default_simulation_lead_hours"] == 6.0
    assert metadata["catalog_default_simulation_tail_hours"] == 12.0
    assert metadata["simulation_lead_hours"] == 4.0
    assert metadata["simulation_tail_hours"] == 18.0
    assert len(train_events) == 1
    assert not eval_events


def test_build_event_catalog_entries_assigns_selection_metadata(tmp_path: Path) -> None:
    base_input = tmp_path / "tests" / "data" / "astlingen" / "Astlingen_SWMM.inp"
    rain_path = base_input.parent / "rain.dat"
    base_input.parent.mkdir(parents=True)
    rain_path.write_text(
        "\n".join(
            [
                "01/01/2000 00:05:00 1.0",
                "01/01/2000 00:10:00 2.0",
            ]
        ),
        encoding="utf-8",
    )
    base_input.write_text(
        "\n".join(
            [
                "[OPTIONS]",
                "START_DATE 01/01/2000",
                "START_TIME 00:00:00",
                "END_DATE 01/02/2000",
                "END_TIME 00:00:00",
                "",
                "[RAINGAGES]",
                "RG1 VOLUME 0:05 1.0 TIMESERIES RAIN1",
                "",
                "[TIMESERIES]",
                'RAIN1 FILE "rain.dat"',
            ]
        ),
        encoding="utf-8",
    )

    entries = build_event_catalog_entries(
        base_input_file=base_input,
        rain_gage_ids=ASTLINGEN_RAIN_GAGE_IDS,
        event_id_prefix="astlingen",
        catalog_years=(2000,),
        interevent_dry_hours=6.0,
    )

    assert len(entries) == 1
    assert entries[0].event_id == "astlingen_20000101_0000"
    assert entries[0].year == 2000
    assert entries[0].month == 1
    assert entries[0].day == 1
    assert entries[0].avg_depth_mm > 0.0


def test_write_event_catalog_persists_generic_catalog_payload(tmp_path: Path) -> None:
    base_input = tmp_path / "tests" / "data" / "astlingen" / "Astlingen_SWMM.inp"
    rain_path = base_input.parent / "rain.dat"
    base_input.parent.mkdir(parents=True)
    rain_path.write_text(
        "\n".join(
            [
                "01/01/2000 00:05:00 1.0",
                "01/01/2000 00:10:00 2.0",
            ]
        ),
        encoding="utf-8",
    )
    base_input.write_text(
        "\n".join(
            [
                "[OPTIONS]",
                "START_DATE 01/01/2000",
                "START_TIME 00:00:00",
                "END_DATE 01/02/2000",
                "END_TIME 00:00:00",
                "",
                "[RAINGAGES]",
                "RG1 VOLUME 0:05 1.0 TIMESERIES RAIN1",
                "",
                "[TIMESERIES]",
                'RAIN1 FILE "rain.dat"',
            ]
        ),
        encoding="utf-8",
    )
    output_path = tmp_path / "catalog.json"

    written_path = write_event_catalog(
        spec=EventCatalogBuildSpec(
            base_input_file=base_input,
            output_path=output_path,
            rain_gage_ids=ASTLINGEN_RAIN_GAGE_IDS,
            catalog_name="astlingen_event_catalog",
            event_id_prefix="astlingen",
            catalog_years=(),
            catalog_year_range=(2000, 2000),
            default_simulation_lead_hours=6.0,
            default_simulation_tail_hours=12.0,
        )
    )

    payload = json.loads(written_path.read_text(encoding="utf-8"))
    assert written_path == output_path.resolve()
    assert payload["catalog_name"] == "astlingen_event_catalog"
    assert payload["catalog_years"] == [2000]
    assert payload["rain_gage_ids"] == list(ASTLINGEN_RAIN_GAGE_IDS)
    assert payload["default_simulation_lead_hours"] == 6.0
    assert payload["default_simulation_tail_hours"] == 12.0
    assert payload["event_count"] == 1
    assert "window_start" not in payload["events"][0]
    assert "window_end" not in payload["events"][0]
    assert "window_duration_hours" not in payload["events"][0]


def test_prepare_catalog_events_rejects_years_missing_from_catalog(
    tmp_path: Path,
) -> None:
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(
        json.dumps(
            {
                "catalog_years": [2000],
                "default_simulation_lead_hours": 6.0,
                "default_simulation_tail_hours": 12.0,
                "events": [
                    {
                        "event_id": "astlingen_20000508_0100",
                        "year": 2000,
                        "month": 5,
                        "day": 8,
                        "rain_start": "2000-05-08T01:00:00",
                        "rain_end": "2000-05-08T03:00:00",
                        "duration_hours": 2.0,
                        "avg_depth_mm": 1.0,
                        "peak_intensity_mm_per_hour": 3.0,
                        "gage_depths_mm": {"RG1": 2.0},
                        "gage_peak_intensity_mm_per_hour": {"RG1": 3.0},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    base_input = _write_base_input(tmp_path)
    selection = CatalogEventSelection(
        catalog_path=catalog_path,
        years=(2000, 2001),
    )

    try:
        prepare_catalog_events(
            shared_root=tmp_path,
            selection=selection,
            base_input_file=base_input,
            default_catalog_path=ASTLINGEN_EVENT_CATALOG_RELATIVE_PATH,
        )
    except ValueError as exc:
        assert "not present in catalog_years" in str(exc).lower()
    else:
        raise AssertionError("Expected ValueError for selection years missing from catalog")


def test_prepare_catalog_events_accepts_multi_year_selection_with_matching_catalog(
    tmp_path: Path,
) -> None:
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(
        json.dumps(
            {
                "catalog_years": [2000, 2001],
                "default_simulation_lead_hours": 6.0,
                "default_simulation_tail_hours": 12.0,
                "events": [
                    {
                        "event_id": "astlingen_20000508_0100",
                        "year": 2000,
                        "month": 5,
                        "day": 8,
                        "rain_start": "2000-05-08T01:00:00",
                        "rain_end": "2000-05-08T03:00:00",
                        "duration_hours": 2.0,
                        "avg_depth_mm": 1.0,
                        "peak_intensity_mm_per_hour": 3.0,
                        "gage_depths_mm": {"RG1": 2.0},
                        "gage_peak_intensity_mm_per_hour": {"RG1": 3.0},
                    },
                    {
                        "event_id": "astlingen_20010601_0100",
                        "year": 2001,
                        "month": 6,
                        "day": 1,
                        "rain_start": "2001-06-01T01:00:00",
                        "rain_end": "2001-06-01T03:00:00",
                        "duration_hours": 2.0,
                        "avg_depth_mm": 2.0,
                        "peak_intensity_mm_per_hour": 4.0,
                        "gage_depths_mm": {"RG1": 8.0},
                        "gage_peak_intensity_mm_per_hour": {"RG1": 6.0},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    base_input = _write_base_input(tmp_path)
    selection = CatalogEventSelection(
        catalog_path=catalog_path,
        years=(2000, 2001),
        validation_split_fraction=0.0,
    )

    train_events, eval_events, metadata = prepare_catalog_events(
        shared_root=tmp_path,
        selection=selection,
        base_input_file=base_input,
        default_catalog_path=ASTLINGEN_EVENT_CATALOG_RELATIVE_PATH,
    )

    assert [event.event_id for event in train_events] == [
        "astlingen_20000508_0100",
        "astlingen_20010601_0100",
    ]
    assert not eval_events
    assert metadata["catalog_years"] == (2000, 2001)
    assert metadata["event_years"] == (2000, 2001)


def test_prepare_catalog_event_split_supports_train_validation_test(
    tmp_path: Path,
) -> None:
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(
        json.dumps(
            {
                "catalog_years": [2000, 2001],
                "default_simulation_lead_hours": 6.0,
                "default_simulation_tail_hours": 12.0,
                "events": [
                    {
                        "event_id": "astlingen_20000508_0100",
                        "year": 2000,
                        "month": 5,
                        "day": 8,
                        "rain_start": "2000-05-08T01:00:00",
                        "rain_end": "2000-05-08T03:00:00",
                        "duration_hours": 2.0,
                        "avg_depth_mm": 1.0,
                        "peak_intensity_mm_per_hour": 3.0,
                        "gage_depths_mm": {"RG1": 2.0},
                        "gage_peak_intensity_mm_per_hour": {"RG1": 3.0},
                    },
                    {
                        "event_id": "astlingen_20000601_0100",
                        "year": 2000,
                        "month": 6,
                        "day": 1,
                        "rain_start": "2000-06-01T01:00:00",
                        "rain_end": "2000-06-01T03:00:00",
                        "duration_hours": 2.0,
                        "avg_depth_mm": 2.0,
                        "peak_intensity_mm_per_hour": 4.0,
                        "gage_depths_mm": {"RG1": 3.0},
                        "gage_peak_intensity_mm_per_hour": {"RG1": 4.0},
                    },
                    {
                        "event_id": "astlingen_20010601_0100",
                        "year": 2001,
                        "month": 6,
                        "day": 1,
                        "rain_start": "2001-06-01T01:00:00",
                        "rain_end": "2001-06-01T03:00:00",
                        "duration_hours": 2.0,
                        "avg_depth_mm": 3.0,
                        "peak_intensity_mm_per_hour": 5.0,
                        "gage_depths_mm": {"RG1": 4.0},
                        "gage_peak_intensity_mm_per_hour": {"RG1": 5.0},
                    },
                    {
                        "event_id": "astlingen_20010715_0100",
                        "year": 2001,
                        "month": 7,
                        "day": 15,
                        "rain_start": "2001-07-15T01:00:00",
                        "rain_end": "2001-07-15T03:00:00",
                        "duration_hours": 2.0,
                        "avg_depth_mm": 4.0,
                        "peak_intensity_mm_per_hour": 6.0,
                        "gage_depths_mm": {"RG1": 5.0},
                        "gage_peak_intensity_mm_per_hour": {"RG1": 6.0},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    base_input = _write_base_input(tmp_path)
    selection = CatalogEventSelection(
        catalog_path=catalog_path,
        years=(2000, 2001),
        validation_split_fraction=0.25,
        test_split_fraction=0.25,
        event_split_seed=7,
    )

    prepared = prepare_catalog_event_split(
        shared_root=tmp_path,
        selection=selection,
        base_input_file=base_input,
        default_catalog_path=ASTLINGEN_EVENT_CATALOG_RELATIVE_PATH,
    )

    assert len(prepared.train_events) == 2
    assert len(prepared.validation_events) == 1
    assert len(prepared.test_events) == 1
    assert prepared.metadata["validation_split_fraction"] == 0.25
    assert prepared.metadata["test_split_fraction"] == 0.25
    assert prepared.metadata["training_event_count"] == 2
    assert prepared.metadata["validation_event_count"] == 1
    assert prepared.metadata["test_event_count"] == 1
    assert set(prepared.metadata["selected_event_ids"]) == {
        "astlingen_20000508_0100",
        "astlingen_20000601_0100",
        "astlingen_20010601_0100",
        "astlingen_20010715_0100",
    }
    assert (
        set(prepared.metadata["training_event_ids"])
        | set(prepared.metadata["validation_event_ids"])
        | set(prepared.metadata["test_event_ids"])
    ) == set(prepared.metadata["selected_event_ids"])


def test_prepare_catalog_cross_validation_folds_builds_fold_sets(
    tmp_path: Path,
) -> None:
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(
        json.dumps(
            {
                "catalog_years": [2000, 2001],
                "default_simulation_lead_hours": 6.0,
                "default_simulation_tail_hours": 12.0,
                "events": [
                    {
                        "event_id": "astlingen_20000508_0100",
                        "year": 2000,
                        "month": 5,
                        "day": 8,
                        "rain_start": "2000-05-08T01:00:00",
                        "rain_end": "2000-05-08T03:00:00",
                        "duration_hours": 2.0,
                        "avg_depth_mm": 1.0,
                        "peak_intensity_mm_per_hour": 3.0,
                        "gage_depths_mm": {"RG1": 2.0},
                        "gage_peak_intensity_mm_per_hour": {"RG1": 3.0},
                    },
                    {
                        "event_id": "astlingen_20000601_0100",
                        "year": 2000,
                        "month": 6,
                        "day": 1,
                        "rain_start": "2000-06-01T01:00:00",
                        "rain_end": "2000-06-01T03:00:00",
                        "duration_hours": 2.0,
                        "avg_depth_mm": 2.0,
                        "peak_intensity_mm_per_hour": 4.0,
                        "gage_depths_mm": {"RG1": 3.0},
                        "gage_peak_intensity_mm_per_hour": {"RG1": 4.0},
                    },
                    {
                        "event_id": "astlingen_20010601_0100",
                        "year": 2001,
                        "month": 6,
                        "day": 1,
                        "rain_start": "2001-06-01T01:00:00",
                        "rain_end": "2001-06-01T03:00:00",
                        "duration_hours": 2.0,
                        "avg_depth_mm": 3.0,
                        "peak_intensity_mm_per_hour": 5.0,
                        "gage_depths_mm": {"RG1": 4.0},
                        "gage_peak_intensity_mm_per_hour": {"RG1": 5.0},
                    },
                    {
                        "event_id": "astlingen_20010715_0100",
                        "year": 2001,
                        "month": 7,
                        "day": 15,
                        "rain_start": "2001-07-15T01:00:00",
                        "rain_end": "2001-07-15T03:00:00",
                        "duration_hours": 2.0,
                        "avg_depth_mm": 4.0,
                        "peak_intensity_mm_per_hour": 6.0,
                        "gage_depths_mm": {"RG1": 5.0},
                        "gage_peak_intensity_mm_per_hour": {"RG1": 6.0},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    base_input = _write_base_input(tmp_path)
    selection = CatalogEventSelection(
        catalog_path=catalog_path,
        years=(2000, 2001),
        event_split_seed=7,
    )

    folds = prepare_catalog_cross_validation_folds(
        shared_root=tmp_path,
        selection=selection,
        base_input_file=base_input,
        num_folds=2,
        default_catalog_path=ASTLINGEN_EVENT_CATALOG_RELATIVE_PATH,
    )

    assert len(folds) == 2
    assert all(isinstance(fold, PreparedCatalogCrossValidationFold) for fold in folds)
    all_validation_ids: set[str] = set()
    selected_ids = {
        "astlingen_20000508_0100",
        "astlingen_20000601_0100",
        "astlingen_20010601_0100",
        "astlingen_20010715_0100",
    }
    for expected_index, fold in enumerate(folds):
        assert fold.fold_index == expected_index
        assert fold.metadata["cross_validation_fold_count"] == 2
        assert fold.metadata["cross_validation_fold_index"] == expected_index
        validation_ids = {event.event_id for event in fold.validation_events}
        training_ids = {event.event_id for event in fold.train_events}
        assert validation_ids
        assert training_ids
        assert training_ids.isdisjoint(validation_ids)
        assert training_ids | validation_ids == selected_ids
        all_validation_ids.update(validation_ids)
    assert all_validation_ids == selected_ids


def test_prepare_catalog_events_uses_test_split_as_eval_when_validation_is_empty(
    tmp_path: Path,
) -> None:
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(
        json.dumps(
            {
                "catalog_years": [2000],
                "default_simulation_lead_hours": 6.0,
                "default_simulation_tail_hours": 12.0,
                "events": [
                    {
                        "event_id": "astlingen_20000508_0100",
                        "year": 2000,
                        "month": 5,
                        "day": 8,
                        "rain_start": "2000-05-08T01:00:00",
                        "rain_end": "2000-05-08T03:00:00",
                        "duration_hours": 2.0,
                        "avg_depth_mm": 1.0,
                        "peak_intensity_mm_per_hour": 3.0,
                        "gage_depths_mm": {"RG1": 2.0},
                        "gage_peak_intensity_mm_per_hour": {"RG1": 3.0},
                    },
                    {
                        "event_id": "astlingen_20000601_0100",
                        "year": 2000,
                        "month": 6,
                        "day": 1,
                        "rain_start": "2000-06-01T01:00:00",
                        "rain_end": "2000-06-01T03:00:00",
                        "duration_hours": 2.0,
                        "avg_depth_mm": 2.0,
                        "peak_intensity_mm_per_hour": 4.0,
                        "gage_depths_mm": {"RG1": 3.0},
                        "gage_peak_intensity_mm_per_hour": {"RG1": 4.0},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    base_input = _write_base_input(tmp_path)
    selection = CatalogEventSelection(
        catalog_path=catalog_path,
        years=(2000,),
        test_split_fraction=0.5,
        event_split_seed=3,
    )

    train_events, eval_events, metadata = prepare_catalog_events(
        shared_root=tmp_path,
        selection=selection,
        base_input_file=base_input,
        default_catalog_path=ASTLINGEN_EVENT_CATALOG_RELATIVE_PATH,
    )

    assert len(train_events) == 1
    assert len(eval_events) == 1
    assert metadata["evaluation_split_source"] == "test"
    assert metadata["evaluation_event_count"] == 1
    assert tuple(event.event_id for event in eval_events) == metadata["evaluation_event_ids"]


def test_prepare_catalog_events_rejects_combined_validation_and_test_split(
    tmp_path: Path,
) -> None:
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(
        json.dumps(
            {
                "catalog_years": [2000, 2001],
                "default_simulation_lead_hours": 6.0,
                "default_simulation_tail_hours": 12.0,
                "events": [
                    {
                        "event_id": "astlingen_20000508_0100",
                        "year": 2000,
                        "month": 5,
                        "day": 8,
                        "rain_start": "2000-05-08T01:00:00",
                        "rain_end": "2000-05-08T03:00:00",
                        "duration_hours": 2.0,
                        "avg_depth_mm": 1.0,
                        "peak_intensity_mm_per_hour": 3.0,
                        "gage_depths_mm": {"RG1": 2.0},
                        "gage_peak_intensity_mm_per_hour": {"RG1": 3.0},
                    },
                    {
                        "event_id": "astlingen_20000601_0100",
                        "year": 2000,
                        "month": 6,
                        "day": 1,
                        "rain_start": "2000-06-01T01:00:00",
                        "rain_end": "2000-06-01T03:00:00",
                        "duration_hours": 2.0,
                        "avg_depth_mm": 2.0,
                        "peak_intensity_mm_per_hour": 4.0,
                        "gage_depths_mm": {"RG1": 3.0},
                        "gage_peak_intensity_mm_per_hour": {"RG1": 4.0},
                    },
                    {
                        "event_id": "astlingen_20010601_0100",
                        "year": 2001,
                        "month": 6,
                        "day": 1,
                        "rain_start": "2001-06-01T01:00:00",
                        "rain_end": "2001-06-01T03:00:00",
                        "duration_hours": 2.0,
                        "avg_depth_mm": 3.0,
                        "peak_intensity_mm_per_hour": 5.0,
                        "gage_depths_mm": {"RG1": 4.0},
                        "gage_peak_intensity_mm_per_hour": {"RG1": 5.0},
                    },
                    {
                        "event_id": "astlingen_20010715_0100",
                        "year": 2001,
                        "month": 7,
                        "day": 15,
                        "rain_start": "2001-07-15T01:00:00",
                        "rain_end": "2001-07-15T03:00:00",
                        "duration_hours": 2.0,
                        "avg_depth_mm": 4.0,
                        "peak_intensity_mm_per_hour": 6.0,
                        "gage_depths_mm": {"RG1": 5.0},
                        "gage_peak_intensity_mm_per_hour": {"RG1": 6.0},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    base_input = _write_base_input(tmp_path)
    selection = CatalogEventSelection(
        catalog_path=catalog_path,
        years=(2000, 2001),
        validation_split_fraction=0.25,
        test_split_fraction=0.25,
        event_split_seed=7,
    )

    try:
        prepare_catalog_events(
            shared_root=tmp_path,
            selection=selection,
            base_input_file=base_input,
            default_catalog_path=ASTLINGEN_EVENT_CATALOG_RELATIVE_PATH,
        )
    except ValueError as exc:
        assert "prepare_catalog_event_split" in str(exc)
    else:
        raise AssertionError(
            "Expected ValueError when both validation_split_fraction and "
            "test_split_fraction are configured for prepare_catalog_events"
        )
