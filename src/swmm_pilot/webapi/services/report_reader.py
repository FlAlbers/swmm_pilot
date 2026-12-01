"""Generated report readers for the web API."""

from __future__ import annotations

from pathlib import Path

from ..models import ReportResponse


def load_report(run_root: Path, *, run_id: str) -> ReportResponse:
    """Return the generated report markdown if present."""
    report_path = run_root / "report" / "report.md"
    if not report_path.exists():
        return ReportResponse(report_path=None, report_markdown=None, asset_base_url=None, available=False)
    return ReportResponse(
        report_path=str(report_path.resolve()),
        report_markdown=report_path.read_text(encoding="utf-8"),
        asset_base_url=f"/api/runs/{run_id}/report/assets",
        available=True,
    )
