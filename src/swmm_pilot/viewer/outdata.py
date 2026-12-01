"""Output reading helpers and viewer data assembly for SWMM OUT files."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np
from swmm.pandas import Output
from swmm.toolkit import output as tk_output
from swmm.toolkit.shared_enum import LinkAttribute, NodeAttribute, SystemAttribute


NODE_QUALITY_BASE_INDEX = NodeAttribute.POLLUT_CONC_0.value
LINK_QUALITY_BASE_INDEX = LinkAttribute.POLLUT_CONC_0.value


def _quality_attr_index(pollutant_index: int | None, *, is_link: bool) -> int:
    """Map a pollutant index to the toolkit quality slot for nodes or links."""
    base = LINK_QUALITY_BASE_INDEX if is_link else NODE_QUALITY_BASE_INDEX
    return base + int(pollutant_index or 0)


def _output_handle(output: Output):
    """Return the SWMM toolkit handle for the active output backend."""
    handle = getattr(output, "handle", None)
    if handle is None:
        handle = getattr(output, "_handle", None)
    if handle is None:
        raise AttributeError("The output backend does not expose a SWMM toolkit handle.")
    return handle


def _element_names(elements) -> List[str]:
    """Normalize node/link collections from different output backends to a name list."""
    if hasattr(elements, "keys"):
        return [str(name) for name in list(elements.keys())]
    return [str(name) for name in list(elements)]


def _element_index(elements, item_id: str) -> int:
    """Resolve one node/link name to its output index across supported backends."""
    if hasattr(elements, "keys"):
        return int(elements[item_id])
    return _element_names(elements).index(item_id)


def _quality_reader_output(output: Output) -> tuple[Output, bool]:
    """Return a name-aware output object for pollutant reads."""
    module = type(output).__module__
    if module.startswith("swmm.pandas"):
        return output, False
    binfile = getattr(output, "binfile", None)
    if not binfile:
        return output, False
    quality_output = Output(str(binfile))
    quality_output.open()
    return quality_output, True


def _coerce_series(values) -> np.ndarray:
    """Normalize toolkit or pyswmm series-like objects into a float numpy array."""
    if hasattr(values, "to_numpy"):
        return np.asarray(values.to_numpy(), dtype=float).reshape(-1)
    if hasattr(values, "values"):
        try:
            values = values.values()
        except Exception:
            values = list(values)
    return np.asarray(list(values), dtype=float).reshape(-1)


def _read_quality_series_fallback(
    output: Output,
    item_id: str,
    pollutant_name: str | None,
    pollutant_index: int | None,
    *,
    is_link: bool,
) -> np.ndarray:
    """Read one pollutant series through a backend that supports name-based pollutant attributes."""
    quality_output, should_close = _quality_reader_output(output)
    try:
        method = getattr(quality_output, "link_series" if is_link else "node_series", None)
        if method is None:
            raise AttributeError("The output backend does not expose pollutant series methods.")
        times = get_times(quality_output)
        attr = _quality_attr_index(pollutant_index, is_link=is_link)
        name_attempts = []
        if pollutant_name is not None:
            clean_name = pollutant_name.strip()
            for name in [clean_name, clean_name.lower(), clean_name.upper()]:
                if name and name not in name_attempts:
                    name_attempts.append(name)
        last_err = None
        for attribute_name in name_attempts:
            try:
                return _coerce_series(method(item_id, attribute_name, asframe=False))
            except Exception as exc:
                last_err = exc
        if times:
            for args in [
                (item_id, attr, times[0], times[-1]),
                (item_id, attr),
            ]:
                try:
                    return _coerce_series(method(*args))
                except Exception as exc:
                    last_err = exc
        raise RuntimeError(f"Failed to read quality series for {item_id}.") from last_err
    finally:
        if should_close:
            try:
                quality_output.close()
            except Exception:
                pass


def load_output(out_path: str) -> Output:
    """Open a SWMM output file."""
    output = Output(out_path)
    output.open()
    return output


def get_times(output: Output) -> List:
    """Return the output timestamps."""
    if hasattr(output, "timeIndex"):
        return list(output.timeIndex)
    return list(output.times)


def get_dt_seconds(times: Sequence) -> np.ndarray:
    """Compute delta time in seconds for each step."""
    if len(times) < 2:
        return np.asarray([0.0], dtype=float)
    dt = [(times[i] - times[i - 1]).total_seconds() for i in range(1, len(times))]
    dt.append(float(np.median(dt)) if dt else 0.0)
    return np.asarray(dt, dtype=float)


def read_node_matrix(
    output: Output,
    node_ids: Sequence[str],
    var: str,
    *,
    pollutant_index: int = 0,
    pollutant_name: str | None = None,
) -> np.ndarray:
    """Read node time series into a [T,N] matrix."""
    series = []
    for node_id in node_ids:
        node_idx = _element_index(output.nodes, node_id)
        if var == "depth":
            attr = NodeAttribute.INVERT_DEPTH
        elif var == "flood_rate":
            attr = NodeAttribute.FLOODING_LOSSES
        elif var in {"total_inflow", "outflow"}:
            attr = NodeAttribute.TOTAL_INFLOW
        elif var == "quality":
            attr = _quality_attr_index(pollutant_index, is_link=False)
        else:
            raise ValueError(f"Unknown node variable: {var}")
        if var == "quality":
            values = _read_quality_series_fallback(
                output, node_id, pollutant_name, pollutant_index, is_link=False
            )
        else:
            values = tk_output.get_node_series(_output_handle(output), node_idx, attr, 0, output.period - 1)
        series.append(np.asarray(values, dtype=float))
    return np.vstack(series).T if series else np.zeros((0, 0), dtype=float)


def read_link_matrix(
    output: Output,
    link_ids: Sequence[str],
    var: str,
    *,
    pollutant_index: int = 0,
    pollutant_name: str | None = None,
) -> np.ndarray:
    """Read link time series into a [T,M] matrix."""
    series = []
    for link_id in link_ids:
        link_idx = _element_index(output.links, link_id)
        if var == "flow_rate":
            attr = LinkAttribute.FLOW_RATE
        elif var == "quality":
            attr = _quality_attr_index(pollutant_index, is_link=True)
        else:
            raise ValueError(f"Unknown link variable: {var}")
        if var == "quality":
            values = _read_quality_series_fallback(
                output, link_id, pollutant_name, pollutant_index, is_link=True
            )
        else:
            values = tk_output.get_link_series(_output_handle(output), link_idx, attr, 0, output.period - 1)
        series.append(np.asarray(values, dtype=float))
    return np.vstack(series).T if series else np.zeros((0, 0), dtype=float)


def compute_flood_volume(flood_rate_tn: np.ndarray, dt_t: np.ndarray) -> np.ndarray:
    """Integrate flood rate to flood volume for each node."""
    if flood_rate_tn.size == 0:
        return np.asarray([], dtype=float)
    return np.sum(flood_rate_tn * dt_t[:, None], axis=0)


def total_flood_rate(output: Output) -> np.ndarray:
    """System total flood rate from the output file."""
    try:
        values = tk_output.get_system_series(
            _output_handle(output), SystemAttribute.FLOOD_LOSSES, 0, output.period - 1
        )
        return np.asarray(values, dtype=float)
    except Exception:
        return np.asarray([], dtype=float)


def read_flow_units(inp_path: str) -> str | None:
    """Read FLOW_UNITS from the SWMM INP [OPTIONS] section."""
    try:
        with open(inp_path, "r", encoding="utf-8", errors="ignore") as fp:
            in_options = False
            for raw in fp:
                line = raw.strip()
                if not line or line.startswith(";"):
                    continue
                if line.startswith("[") and line.endswith("]"):
                    in_options = line.upper() == "[OPTIONS]"
                    continue
                if in_options:
                    parts = line.split()
                    if parts and parts[0].upper() == "FLOW_UNITS":
                        return parts[1] if len(parts) > 1 else None
    except Exception:
        return None
    return None


def format_flow_units(units: str | None) -> str | None:
    """Normalize SWMM flow unit tokens for display."""
    if not units:
        return None
    token = units.strip().lower()
    mapping = {
        "cms": "m^3/s",
        "cmd": "m^3/d",
        "cfs": "ft^3/s",
        "mgd": "MGD",
        "lps": "l/s",
        "lpm": "l/min",
        "mld": "MLD",
    }
    return mapping.get(token, units)


def infer_depth_units(flow_units: str | None) -> str | None:
    """Infer depth units from flow units."""
    if not flow_units:
        return None
    token = flow_units.strip().lower()
    if token in {"cms", "cmd", "lps", "lpm", "mld"}:
        return "m"
    if token in {"cfs", "gpm", "mgd"}:
        return "ft"
    return None


def system_precip_rate(output: Output) -> np.ndarray:
    """Read system precipitation rate."""
    if hasattr(output, "system_series"):
        try:
            series = output.system_series("rainfall", asframe=False)
            return _coerce_series(series)
        except Exception:
            pass
    try:
        values = tk_output.get_system_series(
            _output_handle(output), SystemAttribute.RAINFALL, 0, output.period - 1
        )
        return np.asarray(values, dtype=float)
    except Exception:
        return np.asarray([], dtype=float)


def read_pollutants(inp_path: str) -> List[str]:
    """Read pollutant names from the SWMM INP [POLLUTANTS] section."""
    pollutants: List[str] = []
    try:
        with open(inp_path, "r", encoding="utf-8", errors="ignore") as fp:
            in_section = False
            for raw in fp:
                line = raw.strip()
                if not line or line.startswith(";"):
                    continue
                if line.startswith("[") and line.endswith("]"):
                    in_section = line.upper() == "[POLLUTANTS]"
                    continue
                if in_section:
                    parts = line.split()
                    if parts:
                        pollutants.append(parts[0])
    except Exception:
        return []
    return pollutants


def read_pollutant_units(inp_path: str) -> Dict[str, str]:
    """Read pollutant units from the SWMM INP [POLLUTANTS] section."""
    units: Dict[str, str] = {}
    try:
        with open(inp_path, "r", encoding="utf-8", errors="ignore") as fp:
            in_section = False
            for raw in fp:
                line = raw.strip()
                if not line or line.startswith(";"):
                    continue
                if line.startswith("[") and line.endswith("]"):
                    in_section = line.upper() == "[POLLUTANTS]"
                    continue
                if in_section:
                    parts = line.split()
                    if len(parts) >= 2:
                        units[parts[0]] = parts[1]
    except Exception:
        return {}
    return units


def list_output_pollutants(output: Output) -> List[str]:
    """Return pollutant names reported directly by the open OUT file."""
    if hasattr(output, "pollutants"):
        try:
            return [str(name).strip() for name in list(output.pollutants)]
        except Exception:
            return []
    return []


def get_output_pollutants(output: Output, inp_path: str) -> List[str]:
    """Return display pollutant names, preferring INP casing when it matches the OUT order."""
    output_names = list_output_pollutants(output)
    inp_names = read_pollutants(inp_path)
    if output_names and inp_names and len(output_names) == len(inp_names):
        return inp_names
    if output_names:
        return output_names
    return inp_names


@dataclass
class ViewerQualityData:
    """Cached quality-mode series for a single pollutant."""

    node_quality_tn: np.ndarray
    node_rate_tn: np.ndarray
    flood_rate_tn: np.ndarray
    outfall_rate_tk: np.ndarray
    total_rate_t: np.ndarray
    link_rate_map: np.ndarray
    link_rate_tm: np.ndarray | None


@dataclass
class ViewerDataBundle:
    """All data needed by the Tkinter viewer for one source selection."""

    output: Output
    times: List
    dt_seconds: np.ndarray
    node_ids: List[str]
    link_ids: List[str]
    map_link_ids: List[str]
    plot_node_ids: List[str]
    outfall_plot_ids: List[str]
    outfall_data_ids: List[str]
    depth_tn: np.ndarray
    flood_tn: np.ndarray
    flow_tm: np.ndarray | None
    outfall_tk: np.ndarray
    precip_t: np.ndarray
    total_flood_rate_t: np.ndarray
    flood_volume_n: np.ndarray
    flow_units: str | None
    flow_unit_label: str
    depth_units: str | None
    depth_unit_label: str
    pollutants: List[str]
    output_pollutants: List[str]
    pollutant_units: Dict[str, str]
    quality_cache: Dict[str, ViewerQualityData]

    def close(self) -> None:
        """Close the open OUT handle."""
        try:
            self.output.close()
        except Exception:
            pass

    def quality_data(self, pollutant_name: str) -> ViewerQualityData:
        """Build and cache all quality-mode series derived for one pollutant."""
        cached = self.quality_cache.get(pollutant_name)
        if cached is not None:
            return cached
        source_pollutants = self.output_pollutants or self.pollutants
        if pollutant_name in source_pollutants:
            resolved_name = pollutant_name
            p_idx = source_pollutants.index(pollutant_name)
        else:
            normalized = {name.strip().lower(): idx for idx, name in enumerate(source_pollutants)}
            resolved_idx = normalized.get(pollutant_name.strip().lower())
            if resolved_idx is None:
                raise ValueError(f"Pollutant {pollutant_name!r} not found in output metadata.")
            p_idx = resolved_idx
            resolved_name = source_pollutants[p_idx]
        node_quality_tn = read_node_matrix(
            self.output,
            self.node_ids,
            "quality",
            pollutant_index=p_idx,
            pollutant_name=resolved_name,
        )
        node_inflow_tn = read_node_matrix(self.output, self.node_ids, "total_inflow")
        link_quality_map = (
            read_link_matrix(
                self.output,
                self.map_link_ids,
                "quality",
                pollutant_index=p_idx,
                pollutant_name=resolved_name,
            )
            if self.map_link_ids
            else np.zeros((0, 0), dtype=float)
        )
        link_quality_tm = (
            read_link_matrix(
                self.output,
                self.link_ids,
                "quality",
                pollutant_index=p_idx,
                pollutant_name=resolved_name,
            )
            if self.link_ids
            else None
        )
        outfall_quality_tk = (
            read_node_matrix(
                self.output,
                self.outfall_data_ids,
                "quality",
                pollutant_index=p_idx,
                pollutant_name=resolved_name,
            )
            if self.outfall_data_ids
            else np.zeros((0, 0), dtype=float)
        )
        node_rate_tn = node_quality_tn
        if node_quality_tn.size and node_inflow_tn.size:
            n = min(node_quality_tn.shape[0], node_inflow_tn.shape[0])
            node_rate_tn = node_quality_tn[:n] * node_inflow_tn[:n]
        flood_rate_tn = np.zeros_like(node_quality_tn)
        if node_quality_tn.size and self.flood_tn.size:
            n = min(node_quality_tn.shape[0], self.flood_tn.shape[0])
            flood_rate_tn = node_quality_tn[:n] * self.flood_tn[:n]
        outfall_rate_tk = np.zeros_like(outfall_quality_tk)
        if outfall_quality_tk.size and self.outfall_tk.size:
            n = min(outfall_quality_tk.shape[0], self.outfall_tk.shape[0])
            outfall_rate_tk = outfall_quality_tk[:n] * self.outfall_tk[:n]
        total_rate_t = np.zeros(len(self.times), dtype=float)
        if flood_rate_tn.size:
            total_rate_t[: flood_rate_tn.shape[0]] += flood_rate_tn.sum(axis=1)
        if outfall_rate_tk.size:
            total_rate_t[: outfall_rate_tk.shape[0]] += outfall_rate_tk.sum(axis=1)
        link_rate_map = np.zeros_like(link_quality_map)
        if link_quality_map.size:
            flow_map = (
                self.flow_tm
                if self.map_link_ids == self.link_ids and self.flow_tm is not None
                else read_link_matrix(self.output, self.map_link_ids, "flow_rate")
            )
            n = min(link_quality_map.shape[0], flow_map.shape[0]) if flow_map.size else 0
            if n:
                link_rate_map = np.abs(link_quality_map[:n] * flow_map[:n])
        link_rate_tm = None
        if link_quality_tm is not None and self.flow_tm is not None:
            n = min(link_quality_tm.shape[0], self.flow_tm.shape[0])
            link_rate_tm = np.abs(link_quality_tm[:n] * self.flow_tm[:n])
        cached = ViewerQualityData(
            node_quality_tn=node_quality_tn,
            node_rate_tn=node_rate_tn,
            flood_rate_tn=flood_rate_tn,
            outfall_rate_tk=outfall_rate_tk,
            total_rate_t=total_rate_t,
            link_rate_map=link_rate_map,
            link_rate_tm=link_rate_tm,
        )
        self.quality_cache[pollutant_name] = cached
        return cached


def build_viewer_bundle(
    inp_path: str,
    out_path: str,
    *,
    node_ids: Sequence[str],
    link_ids: Sequence[str],
    plot_node_ids: Sequence[str],
    outfall_plot_ids: Sequence[str],
) -> ViewerDataBundle:
    """Load the full viewer-ready data bundle for one INP/OUT selection."""
    output = load_output(out_path)
    times = get_times(output)
    dt_seconds = get_dt_seconds(times)
    depth_tn = read_node_matrix(output, node_ids, "depth")
    flood_tn = read_node_matrix(output, node_ids, "flood_rate")
    flow_tm = read_link_matrix(output, link_ids, "flow_rate") if link_ids else None
    outfall_data_ids = [oid for oid in outfall_plot_ids if oid in output.nodes]
    outfall_tk = (
        read_node_matrix(output, outfall_data_ids, "total_inflow")
        if outfall_data_ids
        else np.zeros((0, 0), dtype=float)
    )
    precip_t = system_precip_rate(output)
    total_flood_rate_t = flood_tn.sum(axis=1) if flood_tn.size else total_flood_rate(output)
    if total_flood_rate_t.size == 0:
        total_flood_rate_t = np.zeros(len(times), dtype=float)
    flood_volume_n = (
        compute_flood_volume(flood_tn, dt_seconds)
        if flood_tn.size
        else np.zeros(len(node_ids), dtype=float)
    )
    flow_units = getattr(output, "flow_units", None) or read_flow_units(inp_path)
    flow_units_fmt = format_flow_units(flow_units)
    depth_units = getattr(output, "depth_units", None) or infer_depth_units(flow_units)
    output_pollutants = list_output_pollutants(output)
    return ViewerDataBundle(
        output=output,
        times=times,
        dt_seconds=dt_seconds,
        node_ids=list(node_ids),
        link_ids=list(link_ids),
        map_link_ids=[],
        plot_node_ids=list(plot_node_ids),
        outfall_plot_ids=list(outfall_plot_ids),
        outfall_data_ids=outfall_data_ids,
        depth_tn=depth_tn,
        flood_tn=flood_tn,
        flow_tm=flow_tm,
        outfall_tk=outfall_tk,
        precip_t=precip_t,
        total_flood_rate_t=total_flood_rate_t,
        flood_volume_n=flood_volume_n,
        flow_units=flow_units,
        flow_unit_label=f" {flow_units_fmt}" if flow_units_fmt else "",
        depth_units=depth_units,
        depth_unit_label=f" {depth_units}" if depth_units else "",
        pollutants=get_output_pollutants(output, inp_path),
        output_pollutants=output_pollutants,
        pollutant_units=read_pollutant_units(inp_path),
        quality_cache={},
    )
