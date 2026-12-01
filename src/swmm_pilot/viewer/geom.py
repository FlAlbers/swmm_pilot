"""Geometry loading helpers using ``swmm_api`` with parser fallbacks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np

try:
    from swmm_api import read_inp_file
except Exception:  # pragma: no cover - optional dependency during local editing
    read_inp_file = None


SECTION_COORDINATES = "[COORDINATES]"
SECTION_VERTICES = "[VERTICES]"
SECTION_OUTFALLS = "[OUTFALLS]"
SECTION_STORAGE = "[STORAGE]"
LINK_SECTIONS = {"[CONDUITS]", "[PUMPS]", "[WEIRS]", "[ORIFICES]", "[OUTLETS]"}


@dataclass
class Geometry:
    """SWMM geometry for rendering."""

    node_xy: Dict[str, Tuple[float, float]]
    link_poly: Dict[str, np.ndarray]
    link_nodes: Dict[str, Tuple[str, str]]
    outfall_ids: List[str]
    storage_ids: List[str]


def _section_lines(inp_path: str) -> Dict[str, List[str]]:
    """Read the INP file into raw section-name to line-list mappings."""
    sections: Dict[str, List[str]] = {}
    current = ""
    with open(inp_path, "r", encoding="utf-8", errors="ignore") as fp:
        for raw in fp:
            line = raw.strip()
            if not line or line.startswith(";"):
                continue
            if line.startswith("[") and line.endswith("]"):
                current = line.upper()
                sections.setdefault(current, [])
                continue
            if current:
                sections.setdefault(current, []).append(line)
    return sections


def _parse_coordinates(sections: Dict[str, List[str]]) -> Dict[str, Tuple[float, float]]:
    """Parse `[COORDINATES]` into node-id to `(x, y)` pairs."""
    coords: Dict[str, Tuple[float, float]] = {}
    for line in sections.get(SECTION_COORDINATES, []):
        parts = line.split()
        if len(parts) < 3:
            continue
        try:
            coords[parts[0]] = (float(parts[1]), float(parts[2]))
        except ValueError:
            continue
    return coords


def _parse_vertices(sections: Dict[str, List[str]]) -> Dict[str, List[Tuple[float, float]]]:
    """Parse `[VERTICES]` into per-link intermediate polyline points."""
    vertices: Dict[str, List[Tuple[float, float]]] = {}
    for line in sections.get(SECTION_VERTICES, []):
        parts = line.split()
        if len(parts) < 3:
            continue
        try:
            point = (float(parts[1]), float(parts[2]))
        except ValueError:
            continue
        vertices.setdefault(parts[0], []).append(point)
    return vertices


def _parse_links(sections: Dict[str, List[str]]) -> Dict[str, Tuple[str, str]]:
    """Parse supported link sections into link-id to `(from_node, to_node)` pairs."""
    links: Dict[str, Tuple[str, str]] = {}
    for section in LINK_SECTIONS:
        for line in sections.get(section, []):
            parts = line.split()
            if len(parts) < 3:
                continue
            links[parts[0]] = (parts[1], parts[2])
    return links


def _parse_outfalls(sections: Dict[str, List[str]]) -> List[str]:
    """Parse `[OUTFALLS]` and return the outfall node IDs."""
    outfalls: List[str] = []
    for line in sections.get(SECTION_OUTFALLS, []):
        parts = line.split()
        if parts:
            outfalls.append(parts[0])
    return outfalls


def _parse_storage_nodes(sections: Dict[str, List[str]]) -> List[str]:
    """Parse `[STORAGE]` and return the storage node IDs."""
    storage_nodes: List[str] = []
    for line in sections.get(SECTION_STORAGE, []):
        parts = line.split()
        if parts:
            storage_nodes.append(parts[0])
    return storage_nodes


def _coerce_float(value) -> float | None:
    """Convert a value to float when possible, otherwise return `None`."""
    try:
        return float(value)
    except Exception:
        return None


def _get_first_attr(obj, names: Iterable[str]):
    """Return the first matching attribute or dict key from a list of candidate names."""
    for name in names:
        if hasattr(obj, name):
            return getattr(obj, name)
        if isinstance(obj, dict) and name in obj:
            return obj[name]
    return None


def _iter_section_items(section) -> Iterable[tuple[str, object]]:
    """Iterate section entries as `(id, item)` pairs across multiple swmm_api shapes."""
    if section is None:
        return []
    if hasattr(section, "items"):
        try:
            return list(section.items())
        except Exception:
            pass
    if isinstance(section, dict):
        return list(section.items())
    items = []
    for item in section:
        name = _get_first_attr(item, ("name", "Name", "id", "ID"))
        if name is not None:
            items.append((str(name), item))
    return items


def _extract_geometry_swmm_api(inp_path: str) -> Geometry | None:
    """Read geometry from `swmm_api` when the dependency and model data are available."""
    if read_inp_file is None:
        return None
    try:
        inp = read_inp_file(Path(inp_path))
    except Exception:
        return None

    node_xy: Dict[str, Tuple[float, float]] = {}
    outfall_ids: List[str] = []
    storage_ids: List[str] = []
    link_nodes: Dict[str, Tuple[str, str]] = {}
    link_poly: Dict[str, np.ndarray] = {}

    coordinates = getattr(inp, "COORDINATES", None) or getattr(inp, "coordinates", None)
    for node_id, item in _iter_section_items(coordinates):
        x = _coerce_float(_get_first_attr(item, ("x", "X", "x_coord", "XCoord")))
        y = _coerce_float(_get_first_attr(item, ("y", "Y", "y_coord", "YCoord")))
        if x is not None and y is not None:
            node_xy[node_id] = (x, y)

    outfalls = getattr(inp, "OUTFALLS", None) or getattr(inp, "outfalls", None)
    outfall_ids = [node_id for node_id, _ in _iter_section_items(outfalls)]
    storage = getattr(inp, "STORAGE", None) or getattr(inp, "storage", None)
    storage_ids = [node_id for node_id, _ in _iter_section_items(storage)]

    vertices_section = getattr(inp, "VERTICES", None) or getattr(inp, "vertices", None)
    vertices: Dict[str, List[Tuple[float, float]]] = {}
    for link_id, item in _iter_section_items(vertices_section):
        x = _coerce_float(_get_first_attr(item, ("x", "X", "x_coord", "XCoord")))
        y = _coerce_float(_get_first_attr(item, ("y", "Y", "y_coord", "YCoord")))
        if x is not None and y is not None:
            vertices.setdefault(link_id, []).append((x, y))

    for section_name in ("CONDUITS", "PUMPS", "WEIRS", "ORIFICES", "OUTLETS"):
        section = getattr(inp, section_name, None) or getattr(inp, section_name.lower(), None)
        for link_id, item in _iter_section_items(section):
            from_node = _get_first_attr(item, ("from_node", "fromNode", "FromNode", "inlet_node"))
            to_node = _get_first_attr(item, ("to_node", "toNode", "ToNode", "outlet_node"))
            if from_node is None or to_node is None:
                continue
            from_node = str(from_node)
            to_node = str(to_node)
            link_nodes[link_id] = (from_node, to_node)
            pts: List[Tuple[float, float]] = []
            if from_node in node_xy:
                pts.append(node_xy[from_node])
            pts.extend(vertices.get(link_id, []))
            if to_node in node_xy:
                pts.append(node_xy[to_node])
            if len(pts) >= 2:
                link_poly[link_id] = np.asarray(pts, dtype=float)

    if not node_xy and not link_nodes and not outfall_ids and not storage_ids:
        return None
    return Geometry(
        node_xy=node_xy,
        link_poly=link_poly,
        link_nodes=link_nodes,
        outfall_ids=outfall_ids,
        storage_ids=storage_ids,
    )


def load_geometry(inp_path: str) -> Geometry:
    """Load SWMM geometry via ``swmm_api`` first, then INP parsing fallbacks."""
    sections = _section_lines(inp_path)
    fallback_coords = _parse_coordinates(sections)
    fallback_vertices = _parse_vertices(sections)
    fallback_links = _parse_links(sections)
    fallback_outfalls = _parse_outfalls(sections)
    fallback_storage = _parse_storage_nodes(sections)

    geom = _extract_geometry_swmm_api(inp_path)
    node_xy = dict(geom.node_xy) if geom is not None else {}
    link_nodes = dict(geom.link_nodes) if geom is not None else {}
    link_poly = dict(geom.link_poly) if geom is not None else {}
    outfall_ids = list(geom.outfall_ids) if geom is not None else []
    storage_ids = list(geom.storage_ids) if geom is not None else []

    node_xy.update({k: v for k, v in fallback_coords.items() if k not in node_xy})
    for link_id, nodes in fallback_links.items():
        link_nodes.setdefault(link_id, nodes)
    if not outfall_ids:
        outfall_ids = fallback_outfalls
    if not storage_ids:
        storage_ids = fallback_storage

    for link_id, (from_node, to_node) in link_nodes.items():
        if link_id in link_poly:
            continue
        if from_node not in node_xy or to_node not in node_xy:
            continue
        pts: List[Tuple[float, float]] = [node_xy[from_node]]
        pts.extend(fallback_vertices.get(link_id, []))
        pts.append(node_xy[to_node])
        if len(pts) >= 2:
            link_poly[link_id] = np.asarray(pts, dtype=float)

    if not node_xy:
        node_ids = sorted({*fallback_coords.keys(), *{n for pair in link_nodes.values() for n in pair}})
        if not node_ids:
            node_ids = outfall_ids[:]
        if node_ids:
            angles = np.linspace(0.0, 2.0 * np.pi, len(node_ids), endpoint=False)
            for idx, node_id in enumerate(node_ids):
                node_xy[node_id] = (float(np.cos(angles[idx])), float(np.sin(angles[idx])))
            for link_id, (from_node, to_node) in link_nodes.items():
                if from_node in node_xy and to_node in node_xy and link_id not in link_poly:
                    link_poly[link_id] = np.asarray([node_xy[from_node], node_xy[to_node]], dtype=float)

    return Geometry(
        node_xy=node_xy,
        link_poly=link_poly,
        link_nodes=link_nodes,
        outfall_ids=outfall_ids,
        storage_ids=storage_ids,
    )
