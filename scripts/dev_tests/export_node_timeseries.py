from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from pyswmm import Output
from swmm.toolkit import output as tk_output
from swmm.toolkit.shared_enum import NodeAttribute


def _series_from_attr(out: Output, node_idx: int, attr) -> np.ndarray:
    values = tk_output.get_node_series(out.handle, node_idx, attr, 0, out.period - 1)
    return np.asarray(list(values), dtype=float)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export all node time series to CSV.")
    parser.add_argument("--out", required=True, help="Path to .out file")
    parser.add_argument("--node", required=True, help="Node ID")
    parser.add_argument("--csv", required=True, help="Output CSV path")
    args = parser.parse_args()

    out_path = Path(args.out).resolve()
    if not out_path.exists():
        raise FileNotFoundError(f"OUT file not found: {out_path}")

    with Output(str(out_path)) as out:
        if args.node not in out.nodes:
            raise KeyError(f"Node not found in OUT: {args.node}")
        node_idx = out.nodes[args.node]
        times = list(out.times)
        data = {"time": times}

        # Standard node attributes.
        base_attrs = {
            "depth": NodeAttribute.INVERT_DEPTH,
            "head": NodeAttribute.HYDRAULIC_HEAD,
            "lateral_inflow": NodeAttribute.LATERAL_INFLOW,
            "total_inflow": NodeAttribute.TOTAL_INFLOW,
            "flooding_losses": NodeAttribute.FLOODING_LOSSES,
            "ponded_volume": NodeAttribute.PONDED_VOLUME,
        }
        for name, attr in base_attrs.items():
            try:
                data[name] = _series_from_attr(out, node_idx, attr)
            except Exception:
                data[name] = np.full(len(times), np.nan)

        # Pollutant concentrations.
        pollutants = list(getattr(out, "pollutants", []))
        if pollutants:
            base_val = 6
            for i, pol in enumerate(pollutants):
                try:
                    attr_val = base_val + i
                    data[f"pollutant_{pol}"] = _series_from_attr(out, node_idx, attr_val)
                except Exception:
                    data[f"pollutant_{pol}"] = np.full(len(times), np.nan)

        # Align lengths and write CSV.
        min_len = min(len(v) for v in data.values() if hasattr(v, "__len__"))
        for key, val in data.items():
            data[key] = val[:min_len]
        df = pd.DataFrame(data)
        df.to_csv(args.csv, index=False)
        print(f"Wrote {len(df)} rows to {args.csv}")


if __name__ == "__main__":
    main()
