"""Web-native payload builder backed by the actual desktop viewer data stack."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Iterable

import numpy as np

from swmm_pilot.viewer.geom import Geometry, load_geometry
from swmm_pilot.viewer.outdata import ViewerDataBundle, build_viewer_bundle, load_output
from swmm_pilot.viewer.shared import (
    DEFAULT_STARTUP_LINK_IDS,
    DEFAULT_STARTUP_NODE_IDS,
    ViewerPayload,
    control_target_link_id,
    load_control_targets,
    output_ids,
    select_ids,
)

from ..models import (
    ViewerArtifactSummary,
    ViewerControlTarget,
    ViewerLink,
    ViewerNode,
    ViewerSeries,
    ViewerWebPayload,
)
from .viewer_reader import list_viewer_artifacts

MAX_SELECTED_VIEWER_NODES = 25
MAX_SELECTED_VIEWER_LINKS = 12
MIN_PROBABLY_VALID_OUT_BYTES = 4096


def load_viewer_web_payload(
    run_root: Path,
    artifact_id: str,
    *,
    mode: str = "hydraulics",
    pollutant: str | None = None,
    selected_node_ids: list[str] | None = None,
    selected_link_ids: list[str] | None = None,
) -> ViewerWebPayload:
    """Build one web viewer payload from the same source logic as the desktop viewer."""
    return _load_viewer_payload_isolated(
        {
            "kind": "run",
            "run_root": str(run_root),
            "artifact_id": artifact_id,
            "mode": mode,
            "pollutant": pollutant,
            "selected_node_ids": selected_node_ids,
            "selected_link_ids": selected_link_ids,
        }
    )


def load_custom_viewer_web_payload(
    *,
    inp_path: str,
    out_path: str,
    csv_path: str | None = None,
    mode: str = "hydraulics",
    pollutant: str | None = None,
    selected_node_ids: list[str] | None = None,
    selected_link_ids: list[str] | None = None,
) -> ViewerWebPayload:
    """Build one web viewer payload directly from explicit INP/OUT/CSV paths."""
    return _load_viewer_payload_isolated(
        {
            "kind": "custom",
            "inp_path": inp_path,
            "out_path": out_path,
            "csv_path": csv_path,
            "mode": mode,
            "pollutant": pollutant,
            "selected_node_ids": selected_node_ids,
            "selected_link_ids": selected_link_ids,
        }
    )


def _load_viewer_payload_isolated(request: dict[str, object]) -> ViewerWebPayload:
    """Load one viewer payload in a short-lived subprocess.

    The SWMM OUT backend can only open one OUT file per process lifetime
    reliably. Isolating each payload build avoids stale native state between
    sequential web API requests.
    """
    result = subprocess.run(
        [sys.executable, "-m", "swmm_pilot.webapi.services.viewer_payload_worker"],
        input=json.dumps(request),
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        raise RuntimeError(
            "Viewer payload worker failed"
            + (f": {detail}" if detail else ".")
        )
    return ViewerWebPayload.model_validate_json(result.stdout)


def load_viewer_web_payload_local(
    run_root: Path,
    artifact_id: str,
    *,
    mode: str = "hydraulics",
    pollutant: str | None = None,
    selected_node_ids: list[str] | None = None,
    selected_link_ids: list[str] | None = None,
) -> ViewerWebPayload:
    """Build one web viewer payload in the current process."""
    artifact = _find_artifact(run_root, artifact_id)
    return _build_viewer_web_payload(
        artifact=artifact,
        inp_path=artifact.inp_path,
        out_path=artifact.out_path,
        csv_path=artifact.csv_path,
        mode=mode,
        pollutant=pollutant,
        selected_node_ids=selected_node_ids,
        selected_link_ids=selected_link_ids,
    )


def load_custom_viewer_web_payload_local(
    *,
    inp_path: str,
    out_path: str,
    csv_path: str | None = None,
    mode: str = "hydraulics",
    pollutant: str | None = None,
    selected_node_ids: list[str] | None = None,
    selected_link_ids: list[str] | None = None,
) -> ViewerWebPayload:
    """Build one web viewer payload directly from explicit INP/OUT/CSV paths."""
    artifact = ViewerArtifactSummary(
        artifact_id="custom",
        phase="custom",
        episode_base_path=out_path,
        inp_path=inp_path,
        out_path=out_path,
        csv_path=csv_path,
    )
    return _build_viewer_web_payload(
        artifact=artifact,
        inp_path=inp_path,
        out_path=out_path,
        csv_path=csv_path,
        mode=mode,
        pollutant=pollutant,
        selected_node_ids=selected_node_ids,
        selected_link_ids=selected_link_ids,
    )


def _build_viewer_web_payload(
    *,
    artifact: ViewerArtifactSummary,
    inp_path: str | None,
    out_path: str | None,
    csv_path: str | None,
    mode: str = "hydraulics",
    pollutant: str | None = None,
    selected_node_ids: list[str] | None = None,
    selected_link_ids: list[str] | None = None,
) -> ViewerWebPayload:
    """Build one web viewer payload from resolved source paths."""
    if not inp_path or not out_path:
        raise FileNotFoundError(f"Artifact {artifact.artifact_id!r} is missing INP or OUT data.")

    geom = load_geometry(inp_path)
    if not _artifact_has_usable_timeseries(out_path, csv_path):
        return _build_degraded_viewer_payload(
            artifact=artifact,
            inp_path=inp_path,
            out_path=out_path,
            mode=mode,
            pollutant=pollutant,
            probe_output=False,
            message=(
                "Viewer data load was skipped because this episode artifact does not "
                "contain usable time-series results. Showing map-only fallback."
            ),
        )
    selection_warnings: list[str] = []
    try:
        output_node_ids, output_link_ids = _probe_output_ids(out_path)
        resolved_selected_node_ids = _resolve_selected_ids(
            selected_node_ids,
            available_ids=output_node_ids,
            default_ids=_default_startup_node_ids_from_available(output_node_ids),
        )
        resolved_selected_link_ids = _resolve_selected_ids(
            selected_link_ids,
            available_ids=output_link_ids,
            default_ids=_default_startup_link_ids_from_available(output_link_ids),
        )
        resolved_selected_node_ids, node_warning = _truncate_selected_ids(
            resolved_selected_node_ids,
            limit=MAX_SELECTED_VIEWER_NODES,
            label="nodes",
        )
        if node_warning:
            selection_warnings.append(node_warning)
        resolved_selected_link_ids, link_warning = _truncate_selected_ids(
            resolved_selected_link_ids,
            limit=MAX_SELECTED_VIEWER_LINKS,
            label="links",
        )
        if link_warning:
            selection_warnings.append(link_warning)
        bundle, control_target_labels, control_target_ta = _load_selected_bundle(
            geom=geom,
            inp_path=inp_path,
            out_path=out_path,
            csv_path=csv_path,
            selected_node_ids=resolved_selected_node_ids,
            selected_link_ids=resolved_selected_link_ids,
        )
    except Exception as exc:
        return _build_degraded_viewer_payload(
            artifact=artifact,
            inp_path=inp_path,
            out_path=out_path,
            mode=mode,
            pollutant=pollutant,
            message=(
                "Viewer data load was skipped because the OUT file could not be "
                f"loaded eagerly. Showing map-only fallback. Details: {exc}"
            ),
        )
    try:
        payload = _mode_payload(bundle, mode=mode, pollutant=pollutant)

        reported_node_ids = set(output_node_ids)
        reported_link_ids = set(output_link_ids)
        coord_node_ids = list(geom.node_xy)
        node_index = {node_id: idx for idx, node_id in enumerate(bundle.node_ids)}
        outfall_index = {node_id: idx for idx, node_id in enumerate(bundle.outfall_data_ids)}

        nodes = [
            ViewerNode(
                node_id=node_id,
                x=float(geom.node_xy[node_id][0]),
                y=float(geom.node_xy[node_id][1]),
                is_storage=node_id in set(geom.storage_ids),
                is_outfall=node_id in set(geom.outfall_ids),
                reported=node_id in reported_node_ids,
            )
            for node_id in coord_node_ids
        ]
        links = [
            ViewerLink(
                link_id=link_id,
                from_node=geom.link_nodes.get(link_id, (None, None))[0],
                to_node=geom.link_nodes.get(link_id, (None, None))[1],
                points=[[float(point[0]), float(point[1])] for point in np.asarray(poly, dtype=float)],
                reported=link_id in reported_link_ids,
            )
            for link_id, poly in geom.link_poly.items()
        ]

        node_map_series = {
            node_id: [float(value) for value in payload.node_map_tn[:, node_index[node_id]].tolist()]
            for node_id in bundle.node_ids
            if payload.node_map_tn.size and node_id in node_index
        }
        flood_map_series = {
            node_id: [float(value) for value in payload.flood_map_tn[:, node_index[node_id]].tolist()]
            for node_id in bundle.node_ids
            if payload.flood_map_tn.size and node_id in node_index
        }
        outfall_series = {
            node_id: [float(value) for value in payload.outfall_tk[:, outfall_index[node_id]].tolist()]
            for node_id in bundle.outfall_plot_ids
            if payload.outfall_tk.size and node_id in outfall_index
        }
        link_series = {
            link_id: [float(value) for value in payload.link_tm[:, bundle.link_ids.index(link_id)].tolist()]
            for link_id in resolved_selected_link_ids
            if payload.link_tm is not None and link_id in bundle.link_ids
        }
        node_panel_series = [
            ViewerSeries(
                label=node_id,
                values=[float(value) for value in payload.node_tn[:, node_index[node_id]].tolist()],
            )
            for node_id in resolved_selected_node_ids
            if payload.node_tn.size and node_id in node_index
        ]
        link_panel_series = [
            ViewerSeries(
                label=link_id,
                values=[float(value) for value in payload.link_tm[:, bundle.link_ids.index(link_id)].tolist()],
            )
            for link_id in resolved_selected_link_ids
            if payload.link_tm is not None and link_id in bundle.link_ids
        ]
        control_targets = [
            ViewerControlTarget(
                label=label,
                link_id=control_target_link_id(label),
                values=[float(value) for value in control_target_ta[:, idx].tolist()],
            )
            for idx, label in enumerate(control_target_labels)
        ]

        return ViewerWebPayload(
            artifact=artifact,
            data_available=True,
            warning_message=(" ".join(selection_warnings) if selection_warnings else None),
            mode=payload.mode,
            pollutant=payload.pollutant,
            available_modes=(["hydraulics", "water_quality"] if bundle.pollutants else ["hydraulics"]),
            available_pollutants=list(bundle.pollutants),
            times=[str(item) for item in bundle.times],
            map_label=payload.map_label,
            total_title=payload.total_title,
            total_ylabel=payload.total_ylabel,
            node_title=payload.node_title,
            node_ylabel=payload.node_ylabel,
            link_title=payload.link_title,
            link_ylabel=payload.link_ylabel,
            nodes=nodes,
            links=links,
            selected_node_ids=resolved_selected_node_ids,
            selected_link_ids=resolved_selected_link_ids,
            node_map_series=node_map_series,
            flood_map_series=flood_map_series,
            outfall_series=outfall_series,
            link_series=link_series,
            total_series=[float(value) for value in payload.total_t.tolist()],
            precip_series=[float(value) for value in bundle.precip_t.tolist()],
            node_panel_series=node_panel_series,
            link_panel_series=link_panel_series,
            control_targets=control_targets,
        )
    except Exception as exc:
        return _build_degraded_viewer_payload(
            artifact=artifact,
            inp_path=inp_path,
            out_path=out_path,
            mode=mode,
            pollutant=pollutant,
            message=(
                "Viewer data assembly failed after opening the OUT file. "
                f"Showing map-only fallback. Details: {exc}"
            ),
        )
    finally:
        bundle.close()


def _build_degraded_viewer_payload(
    *,
    artifact: ViewerArtifactSummary,
    inp_path: str,
    out_path: str,
    mode: str,
    pollutant: str | None,
    probe_output: bool = True,
    message: str,
) -> ViewerWebPayload:
    """Return a geometry-only fallback payload when eager OUT loading fails."""
    geom = load_geometry(inp_path)
    reported_node_ids: set[str] = set()
    reported_link_ids: set[str] = set()
    if probe_output:
        try:
            probe = load_output(out_path)
            try:
                reported_node_ids = set(output_ids(probe.nodes))
                reported_link_ids = set(output_ids(probe.links))
            finally:
                probe.close()
        except Exception:
            pass

    nodes = [
        ViewerNode(
            node_id=node_id,
            x=float(geom.node_xy[node_id][0]),
            y=float(geom.node_xy[node_id][1]),
            is_storage=node_id in set(geom.storage_ids),
            is_outfall=node_id in set(geom.outfall_ids),
            reported=node_id in reported_node_ids,
        )
        for node_id in geom.node_xy
    ]
    links = [
        ViewerLink(
            link_id=link_id,
            from_node=geom.link_nodes.get(link_id, (None, None))[0],
            to_node=geom.link_nodes.get(link_id, (None, None))[1],
            points=[[float(point[0]), float(point[1])] for point in np.asarray(poly, dtype=float)],
            reported=link_id in reported_link_ids,
        )
        for link_id, poly in geom.link_poly.items()
    ]
    return ViewerWebPayload(
        artifact=artifact,
        data_available=False,
        warning_message=message,
        mode=mode,
        pollutant=pollutant,
        available_modes=["hydraulics"],
        available_pollutants=[],
        times=[],
        map_label="Depth",
        total_title="Total series unavailable",
        total_ylabel="Unavailable",
        node_title="Node series unavailable",
        node_ylabel="Unavailable",
        link_title="Link series unavailable",
        link_ylabel="Unavailable",
        nodes=nodes,
        links=links,
        selected_node_ids=[],
        selected_link_ids=[],
        node_map_series={},
        flood_map_series={},
        outfall_series={},
        link_series={},
        total_series=[],
        precip_series=[],
        node_panel_series=[],
        link_panel_series=[],
        control_targets=[],
    )


def _find_artifact(run_root: Path, artifact_id: str) -> ViewerArtifactSummary:
    artifacts = {item.artifact_id: item for item in list_viewer_artifacts(run_root)}
    try:
        return artifacts[artifact_id]
    except KeyError as exc:
        raise FileNotFoundError(f"Unknown viewer artifact id: {artifact_id}") from exc


def _artifact_has_usable_timeseries(
    out_path: str,
    csv_path: str | None,
) -> bool:
    """Return whether one episode artifact likely contains usable series data."""
    try:
        out_size = os.path.getsize(out_path)
    except OSError:
        return False
    if out_size >= MIN_PROBABLY_VALID_OUT_BYTES:
        return True
    if csv_path and _csv_has_data_rows(csv_path):
        return True
    return False


def _csv_has_data_rows(csv_path: str) -> bool:
    """Return whether one episode CSV has at least one data row after the header."""
    try:
        with open(csv_path, "r", encoding="utf-8", errors="ignore") as fp:
            _header = fp.readline()
            return bool(fp.readline())
    except OSError:
        return False


def _probe_output_ids(out_path: str) -> tuple[list[str], list[str]]:
    """Return reported node/link ids using a cheap metadata probe."""
    probe = load_output(out_path)
    try:
        return output_ids(probe.nodes), output_ids(probe.links)
    finally:
        try:
            probe.close()
        except Exception:
            pass


def _load_selected_bundle(
    *,
    geom: Geometry,
    inp_path: str,
    out_path: str,
    csv_path: str | None,
    selected_node_ids: list[str],
    selected_link_ids: list[str],
) -> tuple[ViewerDataBundle, list[str], np.ndarray]:
    """Load only the selected/default subset of OUT timeseries data."""
    outfall_plot_ids = [node_id for node_id in selected_node_ids if node_id in geom.outfall_ids]
    bundle = build_viewer_bundle(
        inp_path,
        out_path,
        node_ids=selected_node_ids,
        link_ids=selected_link_ids,
        plot_node_ids=selected_node_ids,
        outfall_plot_ids=outfall_plot_ids,
    )
    if csv_path and Path(csv_path).exists():
        labels, values, _ = load_control_targets(csv_path)
    else:
        labels, values = [], np.zeros((0, 0), dtype=float)
    return bundle, labels, values


def _default_startup_node_ids_from_available(available_node_ids: list[str]) -> list[str]:
    preferred = [node_id for node_id in DEFAULT_STARTUP_NODE_IDS if node_id in available_node_ids]
    if preferred:
        return preferred
    return list(available_node_ids[: min(10, len(available_node_ids))])


def _default_startup_link_ids_from_available(available_link_ids: list[str]) -> list[str]:
    preferred = [link_id for link_id in DEFAULT_STARTUP_LINK_IDS if link_id in available_link_ids]
    if preferred:
        return preferred
    return list(available_link_ids[: min(4, len(available_link_ids))])


def _resolve_selected_ids(
    selected_ids: list[str] | None,
    *,
    available_ids: Iterable[str],
    default_ids: list[str],
) -> list[str]:
    available = [str(item) for item in available_ids]
    if selected_ids is None:
        return list(default_ids)
    if selected_ids:
        filtered = [item for item in selected_ids if item in available]
        return filtered
    return []


def _truncate_selected_ids(
    selected_ids: list[str],
    *,
    limit: int,
    label: str,
) -> tuple[list[str], str | None]:
    """Apply a hard selection cap and return an optional warning message."""
    if len(selected_ids) <= limit:
        return selected_ids, None
    truncated = selected_ids[:limit]
    warning = (
        f"Selection limited to {limit} {label} for responsive viewer loading "
        f"(requested {len(selected_ids)})."
    )
    return truncated, warning


def _mode_payload(bundle: ViewerDataBundle, *, mode: str, pollutant: str | None) -> ViewerPayload:
    if mode == "water_quality":
        if not bundle.pollutants:
            raise ValueError("No pollutants found in the selected source.")
        selected = pollutant or bundle.pollutants[0]
        quality = bundle.quality_data(selected)
        unit = bundle.pollutant_units.get(selected, "")
        unit_label = f" {unit}" if unit else ""
        return ViewerPayload(
            mode=mode,
            pollutant=selected,
            node_map_tn=quality.node_quality_tn,
            flood_map_tn=quality.flood_rate_tn,
            outfall_tk=quality.outfall_rate_tk,
            total_t=quality.total_rate_t,
            node_tn=quality.node_rate_tn,
            link_tm=quality.link_rate_tm,
            link_map=quality.link_rate_map,
            map_label=f"{selected} quality{unit_label}",
            total_title="Total pollutant outflow",
            total_ylabel=f"{selected} outflow{unit_label}",
            node_title=f"Node {selected} rate",
            node_ylabel=f"{selected} rate{unit_label}",
            link_title=f"Link {selected} rate",
            link_ylabel=f"{selected} rate{unit_label}",
        )
    map_label = f"Depth{bundle.depth_unit_label}"
    return ViewerPayload(
        mode=mode,
        pollutant=None,
        node_map_tn=bundle.depth_tn,
        flood_map_tn=bundle.flood_tn,
        outfall_tk=bundle.outfall_tk,
        total_t=bundle.total_flood_rate_t,
        node_tn=bundle.depth_tn,
        link_tm=bundle.flow_tm,
        link_map=None,
        map_label=map_label,
        total_title="Flood rate",
        total_ylabel=f"Flood rate{bundle.flow_unit_label}",
        node_title="Node depths",
        node_ylabel=f"Depth{bundle.depth_unit_label}",
        link_title="Flow rate",
        link_ylabel=f"Flow rate{bundle.flow_unit_label}",
    )
