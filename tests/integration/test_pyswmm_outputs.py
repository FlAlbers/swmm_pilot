from __future__ import annotations

"""Integration tests for raw PySWMM report/output generation.

These tests exercise PySWMM outside the gym wrapper to confirm the underlying
simulation stack can still produce report and OUT artifacts.
"""

from pathlib import Path

import pytest
from pyswmm import Simulation


@pytest.mark.integration
def test_pyswmm_can_write_report_and_output_files(swmm_test_inp, tmp_path: Path) -> None:
    # Basic health check for raw PySWMM execution outside the gym wrapper.
    report_path = tmp_path / "swmm_test.rpt"
    output_path = tmp_path / "swmm_test.out"

    with Simulation(
        str(swmm_test_inp),
        reportfile=str(report_path),
        outputfile=str(output_path),
    ) as sim:
        for _ in sim:
            pass

    assert report_path.exists()
    assert output_path.exists()
    assert report_path.stat().st_size > 0
    assert output_path.stat().st_size > 0

    print(
        "pyswmm_output_summary",
        {
            "report_path": str(report_path),
            "report_size": report_path.stat().st_size,
            "output_path": str(output_path),
            "output_size": output_path.stat().st_size,
        },
    )
