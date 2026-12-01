"""Mini script to verify a SWMM .out file can be opened."""

from __future__ import annotations

import argparse

from swmm_pilot.viewer.outdata import load_output, system_precip_rate


def main() -> None:
    parser = argparse.ArgumentParser(description="Check SWMM .out file validity.")
    parser.add_argument("out_path", type=str, help="Path to .out file")
    args = parser.parse_args()

    try:
        output = load_output(args.out_path)
    except Exception as exc:
        print(f"FAILED: {args.out_path}")
        print(f"Error: {exc}")
        raise SystemExit(1)

    try:
        print(f"OK: {args.out_path}")
        print(f"Num nodes: {len(getattr(output, 'nodes', []))}")
        print(f"Num links: {len(getattr(output, 'links', []))}")
        precip_T = system_precip_rate(output)
        if precip_T.size:
            print(f"Precip series: {len(precip_T)} steps (min={precip_T.min():.4f}, max={precip_T.max():.4f})")
        else:
            print("Precip series: none")
    finally:
        try:
            output.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
