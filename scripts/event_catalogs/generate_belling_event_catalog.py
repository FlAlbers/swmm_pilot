"""Generate a precomputed Bellinge rainfall event catalog JSON."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (REPO_ROOT, REPO_ROOT / "src"):
    _path_str = str(_path)
    if _path_str not in sys.path:
        sys.path.insert(0, _path_str)

from swmm_pilot.scenario_tools import EventCatalogBuildSpec, write_event_catalog

RAIN_GAGE_IDS = ("rg5425", "rg5427")
DEFAULT_INPUT = REPO_ROOT / "data/Bellinge/BellingeSWMM_v021_nopervious.inp"
DEFAULT_OUTPUT = REPO_ROOT / "data/Bellinge/bellinge_event_catalog.json"


def _parse_years_arg(value: str | None) -> tuple[int, ...]:
    if value is None or not value.strip():
        return ()
    return tuple(
        int(part.strip())
        for part in value.split(",")
        if part.strip()
    )


def _parse_year_range_arg(value: str | None) -> tuple[int, int] | None:
    if value is None or not value.strip():
        return None
    normalized = value.strip()
    for separator in ("..", ":", "-"):
        if separator in normalized:
            start_text, end_text = normalized.split(separator, 1)
            return int(start_text.strip()), int(end_text.strip())
    raise argparse.ArgumentTypeError(
        "year range must look like 2000-2005, 2000:2005, or 2000..2005"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inp", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--years",
        type=_parse_years_arg,
        default=(2000,),
        help="Comma-separated years, for example 2000,2001,2003",
    )
    parser.add_argument(
        "--year-range",
        "--year_range",
        dest="year_range",
        type=_parse_year_range_arg,
        default=None,
        help="Optional inclusive year range, for example 2000-2005",
    )
    parser.add_argument("--interevent-dry-hours", type=float, default=6.0)
    parser.add_argument("--simulation-lead-hours", type=float, default=6.0)
    parser.add_argument("--simulation-tail-hours", type=float, default=12.0)
    parser.add_argument("--min-event-avg-depth-mm", type=float, default=0.5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = write_event_catalog(
        spec=EventCatalogBuildSpec(
            base_input_file=args.inp,
            output_path=args.output,
            rain_gage_ids=RAIN_GAGE_IDS,
            catalog_name="bellinge_event_catalog",
            event_id_prefix="bellinge",
            catalog_years=args.years,
            catalog_year_range=args.year_range,
            interevent_dry_hours=float(args.interevent_dry_hours),
            default_simulation_lead_hours=float(args.simulation_lead_hours),
            default_simulation_tail_hours=float(args.simulation_tail_hours),
            min_event_avg_depth_mm=float(args.min_event_avg_depth_mm),
        )
    )
    print(output_path)


if __name__ == "__main__":
    main()
