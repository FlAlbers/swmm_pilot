from __future__ import annotations

"""Integration tests for real SWMM/PySWMM startup error wrapping."""

from pathlib import Path

import pytest

from swmm_pilot.env.errors import (
    SwmmInputPreparationError,
    SwmmSimulationStartError,
)
from swmm_pilot.env.swmm_gym import ControlSpec, SwmmGym


def _observation_spec() -> list[str]:
    return [
        "node.ST_ORIFICE.depth",
        "node.ST_ORIFICE.flood_vol_delta",
        "link.OR_SETTING.flow",
        "system.rainfall",
        "system.flood_vol_delta",
        "system.time_sin",
        "system.time_cos",
    ]


def _control_spec() -> ControlSpec:
    return ControlSpec(
        asset_type="orifice",
        target_name="OR_SETTING",
        control_field="setting",
        action_mode="continuous",
        bounds=(0.0, 1.0),
    )


def _write_missing_rainfall_input(base_input: Path, tmp_path: Path) -> Path:
    """Point the external rainfall source to a missing file."""
    lines = base_input.read_text(encoding="utf-8", errors="ignore").splitlines()
    rewritten: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("CTRL_RAIN") and "01/01/2000" in stripped:
            continue
        if stripped.startswith("CTRL_RAIN") and "FILE" in stripped:
            rewritten.append('CTRL_RAIN        FILE "missing_rainfall.dat"')
            continue
        rewritten.append(line)

    if not any('FILE "missing_rainfall.dat"' in line for line in rewritten):
        in_timeseries = False
        for index, line in enumerate(rewritten):
            stripped = line.strip()
            if stripped.upper() == "[TIMESERIES]":
                in_timeseries = True
                continue
            if in_timeseries and stripped.startswith("[") and stripped.endswith("]"):
                rewritten.insert(index, 'CTRL_RAIN        FILE "missing_rainfall.dat"')
                break

    broken_input = tmp_path / "swmm_missing_rain.inp"
    broken_input.write_text("\n".join(rewritten) + "\n", encoding="utf-8")
    return broken_input


def _write_invalid_swmm_input(base_input: Path, tmp_path: Path) -> Path:
    """Create one SWMM input that passes prep but fails at engine open/start."""
    text = base_input.read_text(encoding="utf-8", errors="ignore")
    broken = text.replace("FLOW_UNITS           CMS", "FLOW_UNITS           NOT_A_UNIT", 1)
    broken_input = tmp_path / "swmm_invalid_engine_input.inp"
    broken_input.write_text(broken, encoding="utf-8")
    return broken_input


@pytest.mark.integration
def test_swmm_gym_wraps_missing_external_rainfall_file(
    swmm_test_inp: Path,
    tmp_path: Path,
) -> None:
    env = SwmmGym(
        inp_path=str(_write_missing_rainfall_input(swmm_test_inp, tmp_path)),
        observation_spec=_observation_spec(),
        control_specs=[_control_spec()],
    )

    try:
        with pytest.raises(SwmmInputPreparationError) as exc_info:
            env.reset()
        exc = exc_info.value
        assert exc.phase == "input_preparation"
        assert "Failed to prepare SWMM episode inputs." in str(exc)
        assert "cause: FileNotFoundError:" in str(exc)
        assert "missing_rainfall.dat" in str(exc)
        assert "hotstart: <none>" in str(exc)
        assert isinstance(exc.__cause__, FileNotFoundError)
    finally:
        env.close()


@pytest.mark.integration
def test_swmm_gym_wraps_real_swmm_engine_input_error(
    swmm_test_inp: Path,
    tmp_path: Path,
) -> None:
    broken_input = _write_invalid_swmm_input(swmm_test_inp, tmp_path)
    env = SwmmGym(
        inp_path=str(broken_input),
        observation_spec=_observation_spec(),
        control_specs=[_control_spec()],
    )

    try:
        with pytest.raises(SwmmSimulationStartError) as exc_info:
            env.reset()
        exc = exc_info.value
        assert exc.phase == "simulation_start"
        assert "Failed to start SWMM simulation." in str(exc)
        assert f"input: {broken_input}" in str(exc)
        assert "cause:" in str(exc)
        assert "ERROR 200" in str(exc) or "input file" in str(exc)
        assert isinstance(exc.__cause__, Exception)
    finally:
        env.close()
