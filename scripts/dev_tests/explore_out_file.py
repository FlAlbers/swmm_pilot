from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from pyswmm import Output
from swmm.toolkit import output as tk_output
from swmm.toolkit.shared_enum import LinkAttribute, NodeAttribute


def _coerce_series(values) -> np.ndarray:
    if hasattr(values, "values"):
        try:
            values = values.values()
        except Exception:
            values = list(values)
    return np.asarray(list(values), dtype=float)


def _read_quality_series(out: Output, item_id: str, pollutant: str, *, is_link: bool) -> np.ndarray:
    method = out.link_series if is_link else out.node_series
    attempts = [
        lambda: method(item_id, pollutant),
        lambda: method(item_id, pollutant, 0, out.period - 1),
        lambda: method(pollutant, item_id),
        lambda: method(pollutant, item_id, 0, out.period - 1),
    ]
    last_err = None
    for attempt in attempts:
        try:
            return _coerce_series(attempt())
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Failed to read quality series for {item_id} / {pollutant}") from last_err


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect SWMM OUT pollutant series.")
    parser.add_argument("--out", required=True, help="Path to .out file")
    parser.add_argument("--node", default=None, help="Node ID to inspect")
    parser.add_argument("--link", default=None, help="Link ID to inspect")
    args = parser.parse_args()

    out_path = Path(args.out).resolve()
    if not out_path.exists():
        raise FileNotFoundError(f"OUT file not found: {out_path}")

    with Output(str(out_path)) as out:
        pollutants = list(getattr(out, "pollutants", []))
        if not pollutants:
            print("No pollutants found in output metadata.")
            return
        node_ids = list(out.nodes.keys())
        link_ids = list(out.links.keys())
        node_id = args.node or (node_ids[0] if node_ids else None)
        link_id = args.link or (link_ids[0] if link_ids else None)
        if node_id is None:
            print("No nodes available.")
            return
        print(f"Node for inspection: {node_id}")
        if link_id:
            print(f"Link for inspection: {link_id}")
        print(f"Pollutants: {pollutants}")
        node_idx = out.nodes[node_id]
        node_inflow = tk_output.get_node_series(
            out.handle, node_idx, NodeAttribute.TOTAL_INFLOW, 0, out.period - 1
        )
        node_inflow = _coerce_series(node_inflow)
        link_flow = None
        if link_id:
            link_idx = out.links[link_id]
            link_flow = tk_output.get_link_series(
                out.handle, link_idx, LinkAttribute.FLOW_RATE, 0, out.period - 1
            )
            link_flow = _coerce_series(link_flow)

        for pollutant in pollutants:
            try:
                node_q = _read_quality_series(out, node_id, pollutant, is_link=False)
            except Exception as exc:
                print(f"{pollutant}: node quality read failed: {exc}")
                continue
            n = min(len(node_q), len(node_inflow))
            node_rate = node_q[:n] * node_inflow[:n]
            print(
                f"{pollutant}: node_quality min={node_q.min():.3g} max={node_q.max():.3g} | "
                f"node_rate min={node_rate.min():.3g} max={node_rate.max():.3g}"
            )
            if link_id and link_flow is not None:
                try:
                    link_q = _read_quality_series(out, link_id, pollutant, is_link=True)
                except Exception as exc:
                    print(f"{pollutant}: link quality read failed: {exc}")
                    continue
                m = min(len(link_q), len(link_flow))
                link_rate = link_q[:m] * link_flow[:m]
                print(
                    f"{pollutant}: link_quality min={link_q.min():.3g} max={link_q.max():.3g} | "
                    f"link_rate min={link_rate.min():.3g} max={link_rate.max():.3g}"
                )


if __name__ == "__main__":
    main()
