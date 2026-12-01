"""Generated report infrastructure for SWMM Pilot runs."""

from swmm_pilot.reporting.report import (
    ReportBlockSpec,
    ReportContext,
    build_run_report,
    build_run_report_from_spec,
    write_run_manifest,
)

__all__ = [
    "ReportBlockSpec",
    "ReportContext",
    "build_run_report",
    "build_run_report_from_spec",
    "write_run_manifest",
]
