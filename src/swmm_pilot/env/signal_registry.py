"""Signal registry for SwmmGym observations, logging, and runtime extraction."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Callable, Literal, Sequence

import numpy as np

from swmm_pilot.env.observation_transforms import NormalizedSignalSpec


EntityType = Literal["node", "link", "raingage", "system"]

POLLUTANT_ATTRIBUTE_FAMILIES = {
    "pollut_conc",
    "pollut_rate",
    "pollut_loading",
    "inflow_quality",
    "reactor_quality",
}

@dataclass(frozen=True)
class ParsedAttribute:
    """Canonical representation of one requested attribute."""

    raw_name: str
    canonical_name: str
    pollutant: str | None = None
    window_min: int | None = None


@dataclass(frozen=True)
class SignalReference:
    """PySWMM-shaped scalar signal reference resolved to one registry attribute."""

    ref: str
    entity: EntityType
    entity_id: str | None
    raw_attribute: str


@dataclass(frozen=True)
class CompiledSignal:
    """Validated runtime signal bound to one registry getter."""

    ref: SignalReference
    label: str
    parsed_attribute: ParsedAttribute
    definition: AttributeDefinition
    unit: str | None
    transform: NormalizedSignalSpec | None = None
    source_label: str | None = None

    def read(self, env: Any) -> float:
        """Read the current scalar value from a live env/runtime context."""
        if self.definition.entity_filter is not None and not self.definition.entity_filter(
            env,
            self.ref.entity_id,
        ):
            raise ValueError(
                f"Attribute '{self.ref.raw_attribute}' is not valid for "
                f"{self.ref.entity} '{self.ref.entity_id}'."
            )
        value = float(self.definition.getter(env, self.ref.entity_id, self.parsed_attribute))
        if self.transform is not None:
            return self.transform.apply(value)
        return value


@dataclass(frozen=True)
class AttributeDefinition:
    """One supported feature definition for observation/log extraction."""

    entity: EntityType
    canonical_name: str
    getter: Callable[[Any, str | None, ParsedAttribute], float]
    source: Literal["runtime_native", "stats", "derived"]
    requires_pollutant: bool = False
    units_hint: str | None = None
    entity_filter: Callable[[Any, str | None], bool] | None = None


ATTRIBUTE_ALIASES: dict[tuple[EntityType, str], str] = {
    ("node", "water_level"): "head",
    ("node", "flood_rate"): "flooding",
    ("node", "flood_volume"): "flooding_volume",
    ("node", "flood_vol_delta"): "flood_vol_delta",
    ("link", "setting"): "current_setting",
    ("system", "flood_rate"): "flood_rate_total",
}

SYSTEM_PATH_ALIASES: dict[tuple[str, ...], str] = {
    ("routing_stats", "flooding"): "flood_vol_total",
    ("routing_stats", "flood_rate"): "flood_rate_total",
    ("runoff_stats", "runoff"): "runoff",
    ("runoff_stats", "evaporation"): "evaporation",
    ("runoff_stats", "infiltration"): "infiltration",
}

RAINFALL_PAST_WINDOW_PATTERN = re.compile(r"^rainfall_past_(\d+)min$")
RAINFALL_FORECAST_WINDOW_PATTERN = re.compile(r"^rainfall_forecast_(\d+)min$")

WATER_DENSITY_KG_M3 = 1000.0
GRAVITY_M_S2 = 9.80665
FLOW_UNIT_TO_CMS = {
    "CFS": 0.028316846592,
    "GPM": 6.30901964e-05,
    "MGD": 0.043812636,
    "IMGD": 0.0526167824,
    "AFD": 0.0142764102,
    "CMS": 1.0,
    "LPS": 0.001,
    "MLD": 0.011574074074074073,
}
DEPTH_UNIT_TO_M = {
    "ft": 0.3048,
    "m": 1.0,
}


def _is_pump_link(env: Any, link_id: str | None) -> bool:
    """Best-effort check whether a link id refers to a pump."""
    if link_id is None or not hasattr(env, "_links") or env._links is None:
        return False
    try:
        link = env._links[link_id]
    except Exception:
        return False
    try:
        return bool(link.is_pump())
    except Exception:
        return False


def _safe_stat(container: Any, key: str, default: float = 0.0) -> float:
    """Read a statistics dict entry without raising on missing keys."""
    try:
        return float(container.statistics.get(key, default))
    except Exception:
        return float(default)


def _pollutant_value(value: Any, pollutant: str | None) -> float:
    """Extract one pollutant value from a scalar or pollutant mapping."""
    if isinstance(value, dict):
        if not pollutant:
            raise ValueError("A pollutant suffix is required for pollutant-aware attributes.")
        if pollutant not in value:
            raise KeyError(f"Pollutant '{pollutant}' not found in available pollutant values.")
        return float(value[pollutant])
    if isinstance(value, (list, tuple, np.ndarray)):
        if pollutant is None:
            raise ValueError("A pollutant suffix is required for indexed pollutant values.")
        raise ValueError("Sequence pollutant access is not supported without a name mapping.")
    return float(value)


def _sim_flow_unit(env: Any) -> str | None:
    """Return the current SWMM flow unit name if available."""
    flow_unit = getattr(getattr(env, "_sim", None), "flow_units", None)
    if flow_unit is None:
        return None
    return str(flow_unit).upper()


def _depth_unit_scale_to_m(env: Any) -> float:
    """Return the multiplier from env depth units to meters."""
    units_info = env._build_units_info()
    depth_units = units_info.get("depth_units")
    return DEPTH_UNIT_TO_M.get(depth_units, 1.0)


def _flow_scale_to_cms(env: Any) -> float:
    """Return the multiplier from env flow units to cubic meters per second."""
    flow_units = _sim_flow_unit(env)
    if flow_units is None:
        return 1.0
    return FLOW_UNIT_TO_CMS.get(flow_units, 1.0)


def _get_link_endpoint_node_id(link: Any, attr_names: tuple[str, ...]) -> str:
    """Read one endpoint node id from a link object using common PySWMM names."""
    for attr_name in attr_names:
        value = getattr(link, attr_name, None)
        if value is None:
            continue
        node_id = getattr(value, "nodeid", value)
        if node_id:
            return str(node_id)
    raise AttributeError(f"Could not resolve link endpoint from attributes {attr_names}.")


def _pump_link_node_ids(env: Any, link_id: str | None) -> tuple[str, str]:
    """Return inlet/outlet node ids for one pump link."""
    link = env._links[link_id]
    inlet_id = _get_link_endpoint_node_id(
        link,
        ("inlet_node", "from_node", "fromNode", "inletNode"),
    )
    outlet_id = _get_link_endpoint_node_id(
        link,
        ("outlet_node", "to_node", "toNode", "outletNode"),
    )
    return inlet_id, outlet_id


def _node_depth(env, node_id: str | None, attr: ParsedAttribute) -> float:
    return float(env._nodes[node_id].depth)


def _node_head(env, node_id: str | None, attr: ParsedAttribute) -> float:
    return float(env._nodes[node_id].head)


def _node_flooding(env, node_id: str | None, attr: ParsedAttribute) -> float:
    return float(getattr(env._nodes[node_id], "flooding", 0.0) or 0.0)


def _node_flooding_volume(env, node_id: str | None, attr: ParsedAttribute) -> float:
    return _safe_stat(env._nodes[node_id], "flooding_volume")


def _node_flood_vol_delta(env, node_id: str | None, attr: ParsedAttribute) -> float:
    return float(env._flood_state.node_delta_by_id.get(node_id, 0.0))


def _node_total_inflow(env, node_id: str | None, attr: ParsedAttribute) -> float:
    return float(getattr(env._nodes[node_id], "total_inflow", 0.0) or 0.0)


def _node_total_outflow(env, node_id: str | None, attr: ParsedAttribute) -> float:
    return float(getattr(env._nodes[node_id], "total_outflow", 0.0) or 0.0)


def _node_volume(env, node_id: str | None, attr: ParsedAttribute) -> float:
    return float(getattr(env._nodes[node_id], "volume", 0.0) or 0.0)


def _node_pollut_conc(env, node_id: str | None, attr: ParsedAttribute) -> float:
    return _pollutant_value(getattr(env._nodes[node_id], "pollut_quality", 0.0), attr.pollutant)


def _node_inflow_quality(env, node_id: str | None, attr: ParsedAttribute) -> float:
    return _pollutant_value(getattr(env._nodes[node_id], "inflow_quality", 0.0), attr.pollutant)


def _node_reactor_quality(env, node_id: str | None, attr: ParsedAttribute) -> float:
    return _pollutant_value(getattr(env._nodes[node_id], "reactor_quality", 0.0), attr.pollutant)


def _link_flow(env, link_id: str | None, attr: ParsedAttribute) -> float:
    return float(env._links[link_id].flow)


def _link_depth(env, link_id: str | None, attr: ParsedAttribute) -> float:
    return float(getattr(env._links[link_id], "depth", 0.0) or 0.0)


def _link_volume(env, link_id: str | None, attr: ParsedAttribute) -> float:
    return float(getattr(env._links[link_id], "volume", 0.0) or 0.0)


def _link_froude(env, link_id: str | None, attr: ParsedAttribute) -> float:
    return float(getattr(env._links[link_id], "froude", 0.0) or 0.0)


def _link_current_setting(env, link_id: str | None, attr: ParsedAttribute) -> float:
    return float(getattr(env._links[link_id], "current_setting", 0.0) or 0.0)


def _link_target_setting(env, link_id: str | None, attr: ParsedAttribute) -> float:
    return float(getattr(env._links[link_id], "target_setting", 0.0) or 0.0)


def _pump_flow(env, link_id: str | None, attr: ParsedAttribute) -> float:
    return _link_flow(env, link_id, attr)


def _pump_current_setting(env, link_id: str | None, attr: ParsedAttribute) -> float:
    return _link_current_setting(env, link_id, attr)


def _pump_target_setting(env, link_id: str | None, attr: ParsedAttribute) -> float:
    return _link_target_setting(env, link_id, attr)


def _link_pollut_conc(env, link_id: str | None, attr: ParsedAttribute) -> float:
    return _pollutant_value(getattr(env._links[link_id], "pollut_quality", 0.0), attr.pollutant)


def _link_reactor_quality(env, link_id: str | None, attr: ParsedAttribute) -> float:
    return _pollutant_value(getattr(env._links[link_id], "reactor_quality", 0.0), attr.pollutant)


def _link_pollut_loading(env, link_id: str | None, attr: ParsedAttribute) -> float:
    return _pollutant_value(getattr(env._links[link_id], "total_loading", 0.0), attr.pollutant)


def _link_pollut_rate(env, link_id: str | None, attr: ParsedAttribute) -> float:
    flow = _link_flow(env, link_id, attr)
    conc = _link_pollut_conc(env, link_id, attr)
    return float(flow * conc)


def _raingage_rainfall(env, gage_id: str | None, attr: ParsedAttribute) -> float:
    return float(env._get_raingage_rainfall(gage_id))


def _raingage_rainfall_past_window(env, gage_id: str | None, attr: ParsedAttribute) -> float:
    """Return rainfall depth over a requested past window for one rain gage in mm."""
    if attr.window_min is None:
        raise ValueError("Rain-gage rainfall past-window attributes require a positive window.")
    return float(env._get_raingage_rainfall_past_depth_mm(gage_id, attr.window_min))


def _pump_head_gain(env, link_id: str | None, attr: ParsedAttribute) -> float:
    inlet_id, outlet_id = _pump_link_node_ids(env, link_id)
    inlet_head = float(getattr(env._nodes[inlet_id], "head", 0.0) or 0.0)
    outlet_head = float(getattr(env._nodes[outlet_id], "head", 0.0) or 0.0)
    return float(outlet_head - inlet_head)


def _pump_hydraulic_power(env, link_id: str | None, attr: ParsedAttribute) -> float:
    flow_native = _pump_flow(env, link_id, attr)
    head_gain_native = _pump_head_gain(env, link_id, attr)
    flow_cms = flow_native * _flow_scale_to_cms(env)
    head_gain_m = head_gain_native * _depth_unit_scale_to_m(env)
    return float(WATER_DENSITY_KG_M3 * GRAVITY_M_S2 * flow_cms * head_gain_m)


def _system_rainfall(env, _system_id: str | None, attr: ParsedAttribute) -> float:
    return float(env._get_system_rainfall())


def _system_rainfall_cumulative(env, _system_id: str | None, attr: ParsedAttribute) -> float:
    """Return cumulative rainfall depth across the current episode in mm."""
    return float(env._get_rainfall_cumulative_depth_mm())


def _system_rainfall_past_window(env, _system_id: str | None, attr: ParsedAttribute) -> float:
    """Return rainfall depth over a requested past window in mm."""
    if attr.window_min is None:
        raise ValueError("Rainfall past-window attributes require a positive window.")
    return float(env._get_rainfall_past_depth_mm(attr.window_min))


def _system_rainfall_forecast_window(env, _system_id: str | None, attr: ParsedAttribute) -> float:
    """Return forecast rainfall depth over a requested future window in mm."""
    if attr.window_min is None:
        raise ValueError("Rainfall forecast attributes require a positive window.")
    return float(env._get_rainfall_forecast_depth_mm(attr.window_min))


def _system_runoff_stat(env, key: str, default: float = 0.0) -> float:
    """Read one cumulative runoff stat from the live system-stats object."""
    system_stats = getattr(env, "_system_stats", None)
    if system_stats is None:
        return float(default)
    try:
        runoff_stats = system_stats.runoff_stats
    except Exception:
        return float(default)
    return float(runoff_stats.get(key, default))


def _system_runoff(env, _system_id: str | None, attr: ParsedAttribute) -> float:
    return _system_runoff_stat(env, "runoff")


def _system_evaporation(env, _system_id: str | None, attr: ParsedAttribute) -> float:
    return _system_runoff_stat(env, "evaporation")


def _system_infiltration(env, _system_id: str | None, attr: ParsedAttribute) -> float:
    return _system_runoff_stat(env, "infiltration")


def _system_flood_vol_total(env, _system_id: str | None, attr: ParsedAttribute) -> float:
    return float(env._flood_state.total_volume)


def _system_flood_vol_delta(env, _system_id: str | None, attr: ParsedAttribute) -> float:
    return float(env._flood_state.delta_total_volume)


def _system_flood_rate_total(env, _system_id: str | None, attr: ParsedAttribute) -> float:
    return float(env._flood_state.total_rate)


def _system_time_sin(env, _system_id: str | None, attr: ParsedAttribute) -> float:
    return float(env._get_time_sin_cos()[0])


def _system_time_cos(env, _system_id: str | None, attr: ParsedAttribute) -> float:
    return float(env._get_time_sin_cos()[1])


def _system_episode_elapsed_fraction(env, _system_id: str | None, attr: ParsedAttribute) -> float:
    fraction = env._progress_fraction()
    if fraction is None:
        return 0.0
    return float(fraction)


ATTRIBUTE_REGISTRY: dict[tuple[EntityType, str], AttributeDefinition] = {
    ("node", "depth"): AttributeDefinition("node", "depth", _node_depth, source="runtime_native", units_hint="depth"),
    ("node", "head"): AttributeDefinition("node", "head", _node_head, source="runtime_native", units_hint="depth"),
    ("node", "flooding"): AttributeDefinition("node", "flooding", _node_flooding, source="runtime_native", units_hint="flow"),
    ("node", "flooding_volume"): AttributeDefinition("node", "flooding_volume", _node_flooding_volume, source="stats", units_hint="volume"),
    ("node", "flood_vol_delta"): AttributeDefinition("node", "flood_vol_delta", _node_flood_vol_delta, source="derived", units_hint="volume"),
    ("node", "total_inflow"): AttributeDefinition("node", "total_inflow", _node_total_inflow, source="runtime_native", units_hint="flow"),
    ("node", "total_outflow"): AttributeDefinition("node", "total_outflow", _node_total_outflow, source="runtime_native", units_hint="flow"),
    ("node", "volume"): AttributeDefinition("node", "volume", _node_volume, source="runtime_native", units_hint="volume"),
    ("node", "pollut_conc"): AttributeDefinition("node", "pollut_conc", _node_pollut_conc, source="runtime_native", requires_pollutant=True, units_hint="pollutant_concentration"),
    ("node", "inflow_quality"): AttributeDefinition("node", "inflow_quality", _node_inflow_quality, source="runtime_native", requires_pollutant=True, units_hint="pollutant_concentration"),
    ("node", "reactor_quality"): AttributeDefinition("node", "reactor_quality", _node_reactor_quality, source="runtime_native", requires_pollutant=True, units_hint="pollutant_concentration"),
    ("link", "flow"): AttributeDefinition("link", "flow", _link_flow, source="runtime_native", units_hint="flow"),
    ("link", "depth"): AttributeDefinition("link", "depth", _link_depth, source="runtime_native", units_hint="depth"),
    ("link", "volume"): AttributeDefinition("link", "volume", _link_volume, source="runtime_native", units_hint="volume"),
    ("link", "froude"): AttributeDefinition("link", "froude", _link_froude, source="runtime_native", units_hint="dimensionless"),
    ("link", "current_setting"): AttributeDefinition("link", "current_setting", _link_current_setting, source="runtime_native", units_hint="fraction"),
    ("link", "target_setting"): AttributeDefinition("link", "target_setting", _link_target_setting, source="runtime_native", units_hint="fraction"),
    ("link", "pollut_conc"): AttributeDefinition("link", "pollut_conc", _link_pollut_conc, source="runtime_native", requires_pollutant=True, units_hint="pollutant_concentration"),
    ("link", "reactor_quality"): AttributeDefinition("link", "reactor_quality", _link_reactor_quality, source="runtime_native", requires_pollutant=True, units_hint="pollutant_concentration"),
    ("link", "pollut_loading"): AttributeDefinition("link", "pollut_loading", _link_pollut_loading, source="runtime_native", requires_pollutant=True, units_hint="pollutant_loading"),
    ("link", "pollut_rate"): AttributeDefinition("link", "pollut_rate", _link_pollut_rate, source="derived", requires_pollutant=True, units_hint="pollutant_rate"),
    ("link", "pump_flow"): AttributeDefinition("link","pump_flow",_pump_flow,source="runtime_native",units_hint="flow",entity_filter=_is_pump_link,),
    ("link", "pump_current_setting"): AttributeDefinition("link","pump_current_setting",_pump_current_setting,source="runtime_native",units_hint="fraction",entity_filter=_is_pump_link,),
    ("link", "pump_target_setting"): AttributeDefinition("link","pump_target_setting",_pump_target_setting,source="runtime_native",units_hint="fraction",entity_filter=_is_pump_link,),
    ("link", "pump_head_gain"): AttributeDefinition("link","pump_head_gain",_pump_head_gain,source="derived",units_hint="head",entity_filter=_is_pump_link,),
    ("link", "pump_hydraulic_power"): AttributeDefinition("link","pump_hydraulic_power",_pump_hydraulic_power,source="derived",units_hint="W",entity_filter=_is_pump_link,),
    ("raingage", "rainfall"): AttributeDefinition("raingage", "rainfall", _raingage_rainfall, source="derived", units_hint="rainfall_rate"),
    ("raingage", "rainfall_past_window"): AttributeDefinition("raingage", "rainfall_past_window", _raingage_rainfall_past_window, source="derived", units_hint="rainfall_depth"),
    ("system", "rainfall"): AttributeDefinition("system", "rainfall", _system_rainfall, source="runtime_native", units_hint="rainfall_rate"),
    ("system", "rainfall_cumulative"): AttributeDefinition("system", "rainfall_cumulative", _system_rainfall_cumulative, source="derived", units_hint="rainfall_depth"),
    ("system", "rainfall_past_window"): AttributeDefinition("system", "rainfall_past_window", _system_rainfall_past_window, source="derived", units_hint="rainfall_depth"),
    ("system", "rainfall_forecast_window"): AttributeDefinition("system", "rainfall_forecast_window", _system_rainfall_forecast_window, source="derived", units_hint="rainfall_depth"),
    ("system", "runoff"): AttributeDefinition("system", "runoff", _system_runoff, source="stats", units_hint="volume"),
    ("system", "evaporation"): AttributeDefinition("system", "evaporation", _system_evaporation, source="stats", units_hint="volume"),
    ("system", "infiltration"): AttributeDefinition("system", "infiltration", _system_infiltration, source="stats", units_hint="volume"),
    ("system", "flood_vol_total"): AttributeDefinition("system", "flood_vol_total", _system_flood_vol_total, source="derived", units_hint="volume"),
    ("system", "flood_vol_delta"): AttributeDefinition("system", "flood_vol_delta", _system_flood_vol_delta, source="derived", units_hint="volume"),
    ("system", "flood_rate_total"): AttributeDefinition("system", "flood_rate_total", _system_flood_rate_total, source="derived", units_hint="flow"),
    ("system", "time_sin"): AttributeDefinition("system", "time_sin", _system_time_sin, source="derived", units_hint="dimensionless"),
    ("system", "time_cos"): AttributeDefinition("system", "time_cos", _system_time_cos, source="derived", units_hint="dimensionless"),
    ("system", "episode_elapsed_fraction"): AttributeDefinition("system", "episode_elapsed_fraction", _system_episode_elapsed_fraction, source="derived", units_hint="fraction"),
}


def parse_attribute_name(name: str) -> ParsedAttribute:
    """Split a raw feature name into canonical attribute family and pollutant suffix."""
    past_match = RAINFALL_PAST_WINDOW_PATTERN.match(name)
    if past_match is not None:
        window_min = int(past_match.group(1))
        if window_min <= 0:
            raise ValueError(f"Rainfall past-window duration must be positive in '{name}'.")
        return ParsedAttribute(
            raw_name=name,
            canonical_name="rainfall_past_window",
            window_min=window_min,
        )
    forecast_match = RAINFALL_FORECAST_WINDOW_PATTERN.match(name)
    if forecast_match is not None:
        window_min = int(forecast_match.group(1))
        if window_min <= 0:
            raise ValueError(f"Rainfall forecast duration must be positive in '{name}'.")
        return ParsedAttribute(
            raw_name=name,
            canonical_name="rainfall_forecast_window",
            window_min=window_min,
        )
    for family in sorted(POLLUTANT_ATTRIBUTE_FAMILIES, key=len, reverse=True):
        prefix = f"{family}_"
        if name.startswith(prefix):
            pollutant = name[len(prefix) :]
            if not pollutant:
                raise ValueError(f"Missing pollutant suffix in '{name}'.")
            return ParsedAttribute(raw_name=name, canonical_name=family, pollutant=pollutant)
    return ParsedAttribute(raw_name=name, canonical_name=name)


def resolve_alias(entity: EntityType, canonical_name: str) -> str:
    """Resolve a user-facing alias to its canonical internal attribute name."""
    return ATTRIBUTE_ALIASES.get((entity, canonical_name), canonical_name)


def normalize_attribute(entity: EntityType, name: str) -> ParsedAttribute:
    """Normalize one raw attribute request to a canonical attribute definition."""
    normalized_name = resolve_alias(entity, name)
    parsed = parse_attribute_name(normalized_name)
    return ParsedAttribute(
        raw_name=name,
        canonical_name=resolve_alias(entity, parsed.canonical_name),
        pollutant=parsed.pollutant,
        window_min=parsed.window_min,
    )

def normalize_signal_refs(refs: Sequence[Any]) -> list[str]:
    """Normalize ref-like inputs to canonical PySWMM-style strings."""
    return [parse_signal_reference(raw_signal_ref(ref)).ref for ref in refs]


def raw_signal_ref(ref: Any) -> str:
    """Return the underlying PySWMM-style source ref for raw or transformed specs."""
    if isinstance(ref, NormalizedSignalSpec):
        return ref.source
    return str(ref)


def signal_spec_key(ref: Any) -> tuple[Any, ...]:
    """Return a stable dedupe key that preserves normalization semantics."""
    if isinstance(ref, NormalizedSignalSpec):
        clip = None if ref.clip is None else tuple(ref.clip)
        return ("normalized", ref.source, ref.center, ref.scale, clip, ref.label)
    return ("raw", normalize_signal_refs([ref])[0])


def observation_normalization_metadata(spec: Sequence[Any]) -> dict[str, Any] | None:
    """Return JSON-like metadata for normalized observation entries."""
    features = [
        ref.as_dict()
        for ref in spec
        if isinstance(ref, NormalizedSignalSpec)
    ]
    if not features:
        return None
    return {
        "transform": "affine",
        "feature_count": len(features),
        "features": features,
    }


def observation_spec_rows(spec: Sequence[Any]) -> list[dict[str, str]]:
    """Return report-friendly rows for raw and normalized observation specs."""
    rows: list[dict[str, str]] = []
    for ref in spec:
        is_normalized = isinstance(ref, NormalizedSignalSpec)
        source_ref = raw_signal_ref(ref)
        signal_ref = parse_signal_reference(source_ref)
        row = {
            "domain": signal_ref.entity,
            "id": signal_ref.entity_id or "",
            "attributes": signal_ref.raw_attribute,
            "feature_label": str(ref) if is_normalized else parse_signal_reference(ref).ref,
            "source": source_ref,
            "transform": "",
            "scale": "",
            "center": "",
            "clip": "",
        }
        if is_normalized:
            row.update(
                {
                    "transform": "affine",
                    "scale": str(ref.scale),
                    "center": str(ref.center),
                    "clip": "" if ref.clip is None else json.dumps(list(ref.clip)),
                }
            )
        rows.append(row)
    return rows


def parse_signal_reference(ref: str) -> SignalReference:
    """Parse a PySWMM-shaped reference into one registry-backed signal request."""
    parts = [part.strip() for part in str(ref).split(".") if part.strip()]
    if not parts:
        raise ValueError("Signal reference must not be empty.")
    entity = parts[0]
    if entity not in {"node", "link", "raingage", "system"}:
        raise ValueError(
            f"Signal reference '{ref}' must start with node/link/raingage/system."
        )

    if entity == "system":
        path = tuple(parts[1:])
        if not path:
            raise ValueError(f"System signal reference '{ref}' is missing an attribute path.")
        raw_attribute = SYSTEM_PATH_ALIASES.get(path, ".".join(path))
        normalize_attribute("system", raw_attribute)
        return SignalReference(
            ref=str(ref),
            entity="system",
            entity_id=None,
            raw_attribute=raw_attribute,
        )

    if len(parts) < 3:
        raise ValueError(
            f"Signal reference '{ref}' must have the form {entity}.<id>.<attribute>."
        )
    entity_id = parts[1]
    attr_path = parts[2:]

    if attr_path[0] in {"pollut_quality", "pollut_conc"}:
        if len(attr_path) != 2:
            raise ValueError(
                f"Signal reference '{ref}' requires a pollutant suffix after {attr_path[0]}."
            )
        raw_attribute = f"pollut_conc_{attr_path[1]}"
    elif attr_path[0] == "total_loading":
        if len(attr_path) != 2:
            raise ValueError(
                f"Signal reference '{ref}' requires a pollutant suffix after total_loading."
            )
        raw_attribute = f"pollut_loading_{attr_path[1]}"
    elif attr_path[0] in {"pollut_rate", "inflow_quality", "reactor_quality"}:
        if len(attr_path) != 2:
            raise ValueError(
                f"Signal reference '{ref}' requires a pollutant suffix after {attr_path[0]}."
            )
        raw_attribute = f"{attr_path[0]}_{attr_path[1]}"
    else:
        if len(attr_path) != 1:
            raise ValueError(
                f"Signal reference '{ref}' does not map to a supported scalar attribute."
            )
        raw_attribute = attr_path[0]

    normalize_attribute(entity, raw_attribute)
    return SignalReference(
        ref=str(ref),
        entity=entity,
        entity_id=entity_id,
        raw_attribute=raw_attribute,
    )


class SignalRegistry:
    """Central compiler/resolver for scalar env signals."""

    def compile_request(
        self,
        entity: EntityType,
        entity_id: str | None,
        raw_attribute: str,
        *,
        label: str | None = None,
    ) -> CompiledSignal:
        """Compile one entity/id/attribute request into a runtime signal."""
        parsed = normalize_attribute(entity, raw_attribute)
        key = (entity, parsed.canonical_name)
        if key not in ATTRIBUTE_REGISTRY:
            raise KeyError(f"Unsupported attribute '{raw_attribute}' for entity '{entity}'.")
        definition = ATTRIBUTE_REGISTRY[key]
        if definition.requires_pollutant and not parsed.pollutant:
            raise ValueError(f"Attribute '{raw_attribute}' requires a pollutant suffix.")
        signal_ref = SignalReference(
            ref=label or feature_label(entity, entity_id, raw_attribute),
            entity=entity,
            entity_id=entity_id,
            raw_attribute=raw_attribute,
        )
        return CompiledSignal(
            ref=signal_ref,
            label=label or feature_label(entity, entity_id, raw_attribute),
            parsed_attribute=parsed,
            definition=definition,
            unit=definition.units_hint,
        )

    def compile(self, ref: Any) -> CompiledSignal:
        """Compile one PySWMM-shaped scalar signal reference."""
        if isinstance(ref, NormalizedSignalSpec):
            base = self.compile(ref.source)
            label = ref.label or f"{base.label}__norm"
            return CompiledSignal(
                ref=base.ref,
                label=label,
                parsed_attribute=base.parsed_attribute,
                definition=base.definition,
                unit=None,
                transform=ref,
                source_label=base.label,
            )
        signal_ref = parse_signal_reference(ref)
        return self.compile_request(
            signal_ref.entity,
            signal_ref.entity_id,
            signal_ref.raw_attribute,
            label=signal_ref.ref,
        )

    def compile_many(self, refs: Sequence[Any]) -> list[CompiledSignal]:
        """Compile a sequence of PySWMM-shaped scalar signal references."""
        return [self.compile(ref) for ref in refs]

    def resolve_many(self, env: Any, compiled: Sequence[CompiledSignal]) -> tuple[list[str], np.ndarray]:
        """Resolve several compiled signals into labels and a float32 vector."""
        labels = [signal.label for signal in compiled]
        values = np.asarray([signal.read(env) for signal in compiled], dtype=np.float32)
        return labels, values

    def resolve_dict(self, env: Any, compiled: Sequence[CompiledSignal]) -> dict[str, float]:
        """Resolve several compiled signals into a mapping keyed by signal label."""
        return {
            signal.label: float(signal.read(env))
            for signal in compiled
        }

    def available_signals(self) -> list[dict[str, Any]]:
        """Return discoverable signal metadata across all supported entities."""
        rows: list[dict[str, Any]] = []
        for entity in ("node", "link", "raingage", "system"):
            rows.extend(supported_attributes(entity))
        return rows


SIGNAL_REGISTRY = SignalRegistry()


def feature_label(entity: EntityType, entity_id: str | None, raw_attribute: str) -> str:
    """Build a stable flattened feature label for observations or logs."""
    if entity == "system":
        return f"system:{raw_attribute}"
    return f"{entity}:{entity_id}:{raw_attribute}"


def extract_feature(env: Any, entity: EntityType, entity_id: str | None, raw_attribute: str) -> tuple[str, float]:
    """Extract one scalar feature from the env using the attribute registry."""
    parsed = normalize_attribute(entity, raw_attribute)
    key = (entity, parsed.canonical_name)
    if key not in ATTRIBUTE_REGISTRY:
        raise KeyError(f"Unsupported attribute '{raw_attribute}' for entity '{entity}'.")
    definition = ATTRIBUTE_REGISTRY[key]
    if definition.requires_pollutant and not parsed.pollutant:
        raise ValueError(f"Attribute '{raw_attribute}' requires a pollutant suffix.")
    if definition.entity_filter is not None and not definition.entity_filter(env, entity_id):
        raise ValueError(
            f"Attribute '{raw_attribute}' is not valid for {entity} '{entity_id}'."
        )
    value = definition.getter(env, entity_id, parsed)
    return feature_label(entity, entity_id, raw_attribute), float(value)


def resolve_signal_reference(env: Any, ref: Any) -> tuple[str, float]:
    """Resolve one PySWMM-shaped signal reference to a scalar value."""
    signal_ref = parse_signal_reference(ref)
    _label, value = extract_feature(
        env,
        signal_ref.entity,
        signal_ref.entity_id,
        signal_ref.raw_attribute,
    )
    return signal_ref.ref, float(value)


def resolve_signal_references(env: Any, refs: Sequence[Any]) -> dict[str, float]:
    """Resolve several PySWMM-shaped signal references into a stable mapping."""
    values: dict[str, float] = {}
    for ref in normalize_signal_refs(refs):
        label, value = resolve_signal_reference(env, ref)
        values[label] = value
    return values


def extract_spec_features(env: Any, spec: Sequence[Any]) -> tuple[list[str], np.ndarray]:
    """Extract all scalar features requested by one signal-ref sequence."""
    compiled = SIGNAL_REGISTRY.compile_many(spec)
    return SIGNAL_REGISTRY.resolve_many(env, compiled)


def spec_labels(spec: Sequence[Any]) -> list[str]:
    """Return the flattened feature labels for a signal-ref sequence without live extraction."""
    return [signal.label for signal in SIGNAL_REGISTRY.compile_many(spec)]


def supported_attributes(entity: EntityType) -> list[dict[str, Any]]:
    """Return lightweight discoverable metadata for all supported attributes of one entity."""
    rows: list[dict[str, Any]] = []
    for (row_entity, canonical_name), definition in sorted(ATTRIBUTE_REGISTRY.items()):
        if row_entity != entity:
            continue
        aliases = [
            alias
            for (alias_entity, alias), resolved in ATTRIBUTE_ALIASES.items()
            if alias_entity == entity and resolved == canonical_name
        ]
        rows.append(
            {
                "entity": entity,
                "canonical_name": canonical_name,
                "aliases": aliases,
                "source": definition.source,
                "requires_pollutant": definition.requires_pollutant,
                "units_hint": definition.units_hint,
                "restricted": definition.entity_filter is not None,
            }
        )
    return rows
