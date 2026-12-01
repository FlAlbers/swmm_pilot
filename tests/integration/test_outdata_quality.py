from __future__ import annotations

"""Integration tests for OUT-data helper fidelity on the generic SWMM fixture."""

from pathlib import Path

import numpy as np
import pytest
from pyswmm import Simulation

pytest.importorskip("swmm.pandas")

from swmm.pandas import Output

from swmm_pilot.viewer.outdata import (
    get_output_pollutants,
    get_times,
    load_output,
    read_link_matrix,
    read_node_matrix,
    system_precip_rate,
    total_flood_rate,
)


DEFAULT_NODE = "ST_CONDUIT"
DEFAULT_LINK = "C_STATUS"
DEFAULT_POLLUTANTS = ("CO", "AFS63")
DEFAULT_RTOL = 1e-8
DEFAULT_ATOL = 1e-10


def _coerce_series(values) -> np.ndarray:
    if hasattr(values, "to_numpy"):
        return np.asarray(values.to_numpy(), dtype=float).reshape(-1)
    if hasattr(values, "values"):
        try:
            values = values.values()
        except Exception:
            values = list(values)
    return np.asarray(list(values), dtype=float).reshape(-1)


def _write_runtime_output(inp_path: Path, out_path: Path, report_path: Path) -> None:
    with Simulation(
        str(inp_path),
        reportfile=str(report_path),
        outputfile=str(out_path),
    ) as sim:
        for _ in sim:
            pass


def _resolve_pollutants(out: Output, requested: tuple[str, str]) -> list[str]:
    pollutants = [str(name).strip() for name in list(out.pollutants)]
    normalized = {name.lower(): name for name in pollutants}
    missing = [name for name in requested if name.strip().lower() not in normalized]
    assert not missing, f"Requested pollutants not found in OUT metadata: {missing}"
    return [normalized[name.strip().lower()] for name in requested]


@pytest.mark.integration
def test_outdata_summary_series_are_readable(swmm_test_inp: Path, tmp_path: Path) -> None:
    out_path = tmp_path / "swmm_test.out"
    report_path = tmp_path / "swmm_test.rpt"
    _write_runtime_output(swmm_test_inp, out_path, report_path)

    output = load_output(str(out_path))
    try:
        times = get_times(output)
        assert len(times) > 0

        node_ids = list(output.nodes)
        link_ids = list(output.links)
        sample_nodes = node_ids[: min(3, len(node_ids))]
        sample_links = link_ids[: min(3, len(link_ids))]

        depth_tn = read_node_matrix(output, sample_nodes, "depth")
        flow_tm = read_link_matrix(output, sample_links, "flow_rate")
        precip_t = system_precip_rate(output)
        total_flood_t = total_flood_rate(output)

        assert depth_tn.shape[0] == len(times)
        assert flow_tm.shape[0] == len(times)
        assert precip_t.shape[0] == len(times)
        assert total_flood_t.shape[0] == len(times) or total_flood_t.size == 0
        assert get_output_pollutants(output, str(swmm_test_inp)) == list(DEFAULT_POLLUTANTS)
    finally:
        output.close()


@pytest.mark.integration
def test_outdata_quality_matches_direct_output_reads(
    swmm_test_inp: Path,
    tmp_path: Path,
) -> None:
    out_path = tmp_path / "swmm_test.out"
    report_path = tmp_path / "swmm_test.rpt"
    _write_runtime_output(swmm_test_inp, out_path, report_path)

    with Output(str(out_path)) as out:
        out_pollutants = [str(name).strip() for name in list(out.pollutants)]
        display_pollutants = get_output_pollutants(out, str(swmm_test_inp))
        pollutants = _resolve_pollutants(out, DEFAULT_POLLUTANTS)

        direct_node_depth = _coerce_series(out.node_series(DEFAULT_NODE, "invert_depth", asframe=False))
        via_outdata_node_depth = read_node_matrix(out, [DEFAULT_NODE], "depth")[:, 0]
        assert np.allclose(
            direct_node_depth,
            via_outdata_node_depth,
            rtol=DEFAULT_RTOL,
            atol=DEFAULT_ATOL,
        )

        direct_link_flow = _coerce_series(out.link_series(DEFAULT_LINK, "flow_rate", asframe=False))
        via_outdata_link_flow = read_link_matrix(out, [DEFAULT_LINK], "flow_rate")[:, 0]
        assert np.allclose(
            direct_link_flow,
            via_outdata_link_flow,
            rtol=DEFAULT_RTOL,
            atol=DEFAULT_ATOL,
        )

        direct_node: dict[str, np.ndarray] = {}
        via_outdata_node: dict[str, np.ndarray] = {}
        for pollutant in pollutants:
            idx = out_pollutants.index(pollutant)
            direct_node[pollutant] = _coerce_series(out.node_series(DEFAULT_NODE, pollutant, asframe=False))
            via_outdata_node[pollutant] = read_node_matrix(
                out,
                [DEFAULT_NODE],
                "quality",
                pollutant_index=idx,
                pollutant_name=pollutant,
            )[:, 0]
            assert np.allclose(
                direct_node[pollutant],
                via_outdata_node[pollutant],
                rtol=DEFAULT_RTOL,
                atol=DEFAULT_ATOL,
            )

        direct_link: dict[str, np.ndarray] = {}
        via_outdata_link: dict[str, np.ndarray] = {}
        for pollutant in pollutants:
            idx = out_pollutants.index(pollutant)
            direct_link[pollutant] = _coerce_series(out.link_series(DEFAULT_LINK, pollutant, asframe=False))
            via_outdata_link[pollutant] = read_link_matrix(
                out,
                [DEFAULT_LINK],
                "quality",
                pollutant_index=idx,
                pollutant_name=pollutant,
            )[:, 0]
            assert np.allclose(
                direct_link[pollutant],
                via_outdata_link[pollutant],
                rtol=DEFAULT_RTOL,
                atol=DEFAULT_ATOL,
            )

        first, second = pollutants[:2]
        direct_node_same = np.allclose(direct_node[first], direct_node[second], rtol=DEFAULT_RTOL, atol=DEFAULT_ATOL)
        outdata_node_same = np.allclose(
            via_outdata_node[first], via_outdata_node[second], rtol=DEFAULT_RTOL, atol=DEFAULT_ATOL
        )
        assert not ((not direct_node_same) and outdata_node_same), (
            "outdata collapses distinct node pollutant series to the same values"
        )

        print(
            "outdata_quality_summary",
            {
                "output_pollutants": out_pollutants,
                "display_pollutants": display_pollutants,
                "tested_pollutants": pollutants,
                "node_id": DEFAULT_NODE,
                "link_id": DEFAULT_LINK,
                "node_series_length": len(direct_node_depth),
                "link_series_length": len(direct_link_flow),
            },
        )
