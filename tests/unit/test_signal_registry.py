from __future__ import annotations

"""Unit tests for signal-registry parsing and metadata helpers.

These tests protect the canonical attribute registry, normalized aliases, and
the stable label ordering used for flattened observations and logs.
"""

import numpy as np

from swmm_pilot.env.signal_registry import (
    NormalizedSignalSpec,
    SIGNAL_REGISTRY,
    extract_feature,
    extract_spec_features,
    normalize_signal_refs,
    normalize_attribute,
    observation_normalization_metadata,
    observation_spec_rows,
    parse_attribute_name,
    parse_signal_reference,
    resolve_signal_reference,
    spec_labels,
    supported_attributes,
)
from swmm_pilot import signal


def test_parse_attribute_name_extracts_pollutant_suffix() -> None:
    # Pollutant-aware feature names encode the pollutant in the raw string.
    # Parsing should split the attribute family from that suffix.
    parsed = parse_attribute_name("pollut_conc_TSS")
    assert parsed.canonical_name == "pollut_conc"
    assert parsed.pollutant == "TSS"


def test_normalize_attribute_resolves_aliases() -> None:
    # User-facing aliases should normalize to the canonical names used inside
    # the registry so specs, docs, and extraction stay aligned.
    assert normalize_attribute("node", "water_level").canonical_name == "head"
    assert normalize_attribute("link", "setting").canonical_name == "current_setting"
    assert normalize_attribute("system", "flood_rate").canonical_name == "flood_rate_total"


def test_normalize_attribute_parses_variable_rainfall_windows() -> None:
    # Rainfall windows should be user-selectable without one registry entry per horizon.
    past = normalize_attribute("system", "rainfall_past_150min")
    forecast = normalize_attribute("system", "rainfall_forecast_150min")

    assert past.canonical_name == "rainfall_past_window"
    assert past.window_min == 150
    assert forecast.canonical_name == "rainfall_forecast_window"
    assert forecast.window_min == 150


def test_parse_signal_reference_maps_pyswmm_style_paths() -> None:
    # PySWMM-shaped references should resolve onto the existing scalar registry
    # without forcing users to learn a second naming scheme.
    link_ref = parse_signal_reference("link.V2.pollut_quality.TSS")
    system_ref = parse_signal_reference("system.routing_stats.flooding")

    assert link_ref.entity == "link"
    assert link_ref.entity_id == "V2"
    assert link_ref.raw_attribute == "pollut_conc_TSS"
    assert system_ref.entity == "system"
    assert system_ref.entity_id is None
    assert system_ref.raw_attribute == "flood_vol_total"


def test_parse_signal_reference_supports_rain_gage_paths() -> None:
    gage_ref = parse_signal_reference("raingage.RG1.rainfall")

    assert gage_ref.entity == "raingage"
    assert gage_ref.entity_id == "RG1"
    assert gage_ref.raw_attribute == "rainfall"


def test_parse_signal_reference_supports_rain_gage_past_window_paths() -> None:
    gage_ref = parse_signal_reference("raingage.RG1.rainfall_past_30min")

    assert gage_ref.entity == "raingage"
    assert gage_ref.entity_id == "RG1"
    assert gage_ref.raw_attribute == "rainfall_past_30min"


def test_extract_feature_uses_rain_gage_past_window() -> None:
    class FakeEnv:
        def _get_raingage_rainfall_past_depth_mm(self, gage_id: str | None, window_min: int) -> float:
            assert gage_id == "RG1"
            return float(window_min) / 5.0

    label, value = extract_feature(FakeEnv(), "raingage", "RG1", "rainfall_past_30min")

    assert label == "raingage:RG1:rainfall_past_30min"
    assert value == 6.0


def test_signal_registry_compiles_pyswmm_refs_consistently() -> None:
    refs = ["node.J1.depth", "link.C1.flow", "raingage.RG1.rainfall", "system.rainfall"]
    assert [signal.label for signal in SIGNAL_REGISTRY.compile_many(refs)] == refs


def test_spec_labels_return_stable_flattened_order() -> None:
    # Labels define the order of flattened features in observations/logs, so
    # the iteration order must stay stable.
    refs = [
        "node.J1.depth",
        "node.J1.head",
        "link.C1.flow",
        "raingage.RG1.rainfall",
        "system.rainfall",
    ]
    assert spec_labels(refs) == [
        "node.J1.depth",
        "node.J1.head",
        "link.C1.flow",
        "raingage.RG1.rainfall",
        "system.rainfall",
    ]


def test_extract_feature_uses_variable_rainfall_forecast_window() -> None:
    # Dynamic forecast attributes should preserve the raw label and pass the parsed horizon.
    class FakeEnv:
        def _get_rainfall_forecast_depth_mm(self, horizon_min: int) -> float:
            return float(horizon_min) / 10.0

    label, value = extract_feature(FakeEnv(), "system", None, "rainfall_forecast_150min")

    assert label == "system:rainfall_forecast_150min"
    assert value == 15.0


def test_extract_feature_uses_episode_elapsed_fraction() -> None:
    class FakeEnv:
        def _progress_fraction(self) -> float:
            return 0.375

    label, value = extract_feature(FakeEnv(), "system", None, "episode_elapsed_fraction")

    assert label == "system:episode_elapsed_fraction"
    assert value == 0.375


def test_extract_feature_defaults_unknown_episode_elapsed_fraction_to_zero() -> None:
    class FakeEnv:
        def _progress_fraction(self) -> None:
            return None

    label, value = extract_feature(FakeEnv(), "system", None, "episode_elapsed_fraction")

    assert label == "system:episode_elapsed_fraction"
    assert value == 0.0


def test_resolve_signal_reference_uses_existing_registry_logic() -> None:
    # Signal references should be a thin projection over the same underlying
    # attribute getters used by observation extraction.
    class FakeLink:
        flow = 2.5
        pollut_quality = {"TSS": 4.0}

    class FakeEnv:
        _links = {"C1": FakeLink()}

    label, value = resolve_signal_reference(FakeEnv(), "link.C1.pollut_rate.TSS")

    assert label == "link.C1.pollut_rate.TSS"
    assert value == 10.0


def test_normalize_signal_refs_canonicalizes_ref_like_inputs() -> None:
    class RefLike:
        def __str__(self) -> str:
            return "system.routing_stats.flooding"

    refs = normalize_signal_refs([RefLike(), "node.J1.depth"])

    assert refs == ["system.routing_stats.flooding", "node.J1.depth"]


def test_extract_spec_features_uses_ref_sequences() -> None:
    class FakeNode:
        depth = 1.25

    class FakeEnv:
        _nodes = {"J1": FakeNode()}

        def _get_system_rainfall(self) -> float:
            return 2.5

    labels, values = extract_spec_features(FakeEnv(), ["node.J1.depth", "system.rainfall"])

    assert labels == ["node.J1.depth", "system.rainfall"]
    assert values.tolist() == [1.25, 2.5]


def test_extract_spec_features_applies_normalized_signal_transform() -> None:
    class FakeNode:
        depth = 6.0

    class FakeEnv:
        _nodes = {"J1": FakeNode()}

    spec = [
        signal.node("J1").depth.normalized(
            scale=4.0,
            center=2.0,
            clip=(0.0, 1.0),
            label="J1_depth_scaled",
        )
    ]

    labels, values = extract_spec_features(FakeEnv(), spec)

    assert labels == ["J1_depth_scaled"]
    assert values.tolist() == [1.0]


def test_normalize_signal_refs_uses_raw_source_for_normalized_specs() -> None:
    spec = NormalizedSignalSpec(source="system.rainfall", scale=10.0)

    assert normalize_signal_refs([spec]) == ["system.rainfall"]
    assert spec_labels([spec]) == ["system.rainfall__norm"]


def test_observation_normalization_metadata_summarizes_normalized_specs() -> None:
    spec = [
        signal.node("J1").depth.normalized(scale=2.0, label="J1_depth_norm"),
        signal.system().rainfall,
    ]

    metadata = observation_normalization_metadata(spec)

    assert metadata is not None
    assert metadata["transform"] == "affine"
    assert metadata["feature_count"] == 1
    assert metadata["features"][0]["source"] == "node.J1.depth"
    assert metadata["features"][0]["scale"] == 2.0
    assert metadata["features"][0]["feature_label"] == "J1_depth_norm"


def test_observation_spec_rows_include_normalization_columns() -> None:
    rows = observation_spec_rows(
        [
            signal.node("J1").depth.normalized(
                scale=2.0,
                clip=(0.0, 2.0),
                label="J1_depth_norm",
            ),
            signal.system().rainfall,
        ]
    )

    assert rows[0]["domain"] == "node"
    assert rows[0]["id"] == "J1"
    assert rows[0]["attributes"] == "depth"
    assert rows[0]["feature_label"] == "J1_depth_norm"
    assert rows[0]["source"] == "node.J1.depth"
    assert rows[0]["transform"] == "affine"
    assert rows[0]["scale"] == "2.0"
    assert rows[0]["clip"] == "[0.0, 2.0]"
    assert rows[1]["transform"] == ""


def test_supported_attributes_include_runtime_discoverability_metadata() -> None:
    # Discoverability should expose the runtime-relevant attribute contract
    # without carrying explanatory documentation fields.
    link_attributes = supported_attributes("link")
    pump_power = next(
        row for row in link_attributes if row["canonical_name"] == "pump_hydraulic_power"
    )
    assert pump_power["source"] == "derived"
    assert pump_power["restricted"] is True
    assert pump_power["units_hint"] == "W"
    assert "formula" not in pump_power
    assert "depends_on" not in pump_power


def test_supported_attributes_rows_are_json_like() -> None:
    # The metadata payload should stay simple enough to serialize or expose in UIs.
    rows = supported_attributes("system")
    assert rows
    for row in rows:
        for value in row.values():
            assert not isinstance(value, np.ndarray)
