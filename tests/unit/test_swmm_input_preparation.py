from __future__ import annotations

"""Unit tests for env-side SWMM input preparation."""

from pathlib import Path

from swmm_pilot.env.support.input_preparation import prepare_reporting_input

def test_prepare_reporting_input_applies_runtime_options(tmp_path: Path) -> None:
    # Runtime event overrides should create a temporary input without changing the base file.
    inp_path = tmp_path / "base.inp"
    inp_path.write_text("[OPTIONS]\nSTART_DATE          01/01/2000\n", encoding="utf-8")

    prepared = prepare_reporting_input(
        inp_path=str(inp_path),
        observation_spec=[],
        log_spec=None,
        auto_configure=False,
        artifact_base_path=None,
        input_overrides={"options": {"START_DATE": "01/02/2000"}},
    )

    runtime_path = Path(prepared.run_inp_path)

    assert runtime_path != inp_path
    assert runtime_path.read_text(encoding="utf-8") == (
        "[OPTIONS]\n"
        "START_DATE          01/02/2000\n"
        "REPORT_START_DATE   01/02/2000\n"
    )
    assert inp_path.read_text(encoding="utf-8") == "[OPTIONS]\nSTART_DATE          01/01/2000\n"
    runtime_path.unlink(missing_ok=True)


def test_prepare_reporting_input_resolves_relative_file_references(tmp_path: Path) -> None:
    # Runtime temp inputs need absolute support-file paths because they live outside the model dir.
    rain_path = tmp_path / "rain.dat"
    rain_path.write_text("RG1 2000 1 1 0 0 0.1\n", encoding="utf-8")
    inp_path = tmp_path / "base.inp"
    inp_path.write_text('[TIMESERIES]\nrain1 FILE "rain.dat"\n', encoding="utf-8")

    prepared = prepare_reporting_input(
        inp_path=str(inp_path),
        observation_spec=[],
        log_spec=None,
        auto_configure=False,
        artifact_base_path=None,
        input_overrides={"options": {"START_DATE": "01/02/2000"}},
    )
    runtime_path = Path(prepared.run_inp_path)

    assert f'FILE "{rain_path.as_posix()}"' in runtime_path.read_text(encoding="utf-8")
    runtime_path.unlink(missing_ok=True)


def test_prepare_reporting_input_syncs_report_start_with_runtime_window(tmp_path: Path) -> None:
    # Event-window overrides should keep REPORT_START_* aligned with the new start.
    inp_path = tmp_path / "base.inp"
    inp_path.write_text(
        "\n".join(
            [
                "[OPTIONS]",
                "START_DATE          10/15/2000",
                "START_TIME          16:00:00",
                "REPORT_START_DATE   10/15/2000",
                "REPORT_START_TIME   16:00:00",
                "END_DATE            10/16/2000",
                "END_TIME            00:00:00",
                "",
            ]
        ),
        encoding="utf-8",
    )

    prepared = prepare_reporting_input(
        inp_path=str(inp_path),
        observation_spec=[],
        log_spec=None,
        auto_configure=False,
        artifact_base_path=None,
        input_overrides={
            "options": {
                "START_DATE": "10/04/2000",
                "START_TIME": "02:00:00",
                "END_DATE": "10/04/2000",
                "END_TIME": "22:00:00",
            }
        },
    )
    runtime_path = Path(prepared.run_inp_path)
    runtime_text = runtime_path.read_text(encoding="utf-8")

    assert "START_DATE          10/04/2000" in runtime_text
    assert "START_TIME          02:00:00" in runtime_text
    assert "REPORT_START_DATE   10/04/2000" in runtime_text
    assert "REPORT_START_TIME   02:00:00" in runtime_text
    assert "END_DATE            10/04/2000" in runtime_text
    assert "END_TIME            22:00:00" in runtime_text
    runtime_path.unlink(missing_ok=True)


def test_prepare_reporting_input_auto_configures_exact_report_subset(tmp_path: Path) -> None:
    inp_path = tmp_path / "base.inp"
    inp_path.write_text(
        "\n".join(
            [
                "[REPORT]",
                "CONTROLS YES",
                "SUBCATCHMENTS ALL",
                "NODES ALL",
                "LINKS ALL",
                "",
            ]
        ),
        encoding="utf-8",
    )

    prepared = prepare_reporting_input(
        inp_path=str(inp_path),
        observation_spec=["node.J1.depth"],
        log_spec=["link.L1.flow"],
        signal_refs=("node.J1.depth", "link.L1.flow"),
        auto_configure=True,
        artifact_base_path=None,
    )
    runtime_path = Path(prepared.run_inp_path)
    runtime_text = runtime_path.read_text(encoding="utf-8")

    assert "CONTROLS YES" in runtime_text
    assert "SUBCATCHMENTS NONE" in runtime_text
    assert "NODES J1" in runtime_text
    assert "LINKS L1" in runtime_text
    assert "NODES ALL" not in runtime_text
    assert "LINKS ALL" not in runtime_text
    runtime_path.unlink(missing_ok=True)


def test_prepare_reporting_input_applies_explicit_report_target_overrides(tmp_path: Path) -> None:
    inp_path = tmp_path / "base.inp"
    inp_path.write_text("[REPORT]\nCONTROLS YES\nNODES ALL\nLINKS ALL\n", encoding="utf-8")

    prepared = prepare_reporting_input(
        inp_path=str(inp_path),
        observation_spec=[],
        log_spec=None,
        auto_configure=False,
        report_targets={
            "NODES": ("J1", "J2"),
            "LINKS": "NONE",
            "SUBCATCHMENTS": "NONE",
        },
        artifact_base_path=None,
    )
    runtime_path = Path(prepared.run_inp_path)
    runtime_text = runtime_path.read_text(encoding="utf-8")

    assert "NODES J1 J2" in runtime_text
    assert "LINKS NONE" in runtime_text
    assert "SUBCATCHMENTS NONE" in runtime_text
    runtime_path.unlink(missing_ok=True)
