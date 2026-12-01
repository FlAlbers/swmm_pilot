from __future__ import annotations

"""Unit tests for SwmmGym constructor validation.

These tests focus on invalid configuration combinations that should be rejected
before any live simulation is started.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest

import swmm_pilot.env.swmm_gym as swmm_gym_module
from swmm_pilot.env.errors import SwmmSimulationStartError
from swmm_pilot.env.swmm_gym import ControlSpec, SwmmGym


def _observation_spec() -> list[str]:
    return [
        "node.ST_ORIFICE.depth",
        "node.ST_ORIFICE.flood_vol_delta",
        "system.rainfall",
        "system.flood_vol_delta",
        "system.time_sin",
        "system.time_cos",
    ]


def _continuous_target(name: str = "OR_SETTING") -> ControlSpec:
    return ControlSpec(
        asset_type="orifice",
        target_name=name,
        control_field="setting",
        action_mode="continuous",
        bounds=(0.0, 1.0),
    )


def test_swmm_gym_allows_empty_control_inputs_for_baseline_runs(swmm_test_inp) -> None:
    # Empty control specs are allowed so direct baseline runs can replay
    # the model's native control logic without an RL control surface.
    env = SwmmGym(
        inp_path=str(swmm_test_inp),
        observation_spec=_observation_spec(),
        control_specs=[],
    )
    try:
        assert env.control_specs == []
    finally:
        env.close()


def test_swmm_gym_derives_rain_windows_from_specs(swmm_test_inp) -> None:
    # Past-rainfall buffering should be driven entirely by requested system features.
    env = SwmmGym(
        inp_path=str(swmm_test_inp),
        observation_spec=[
            "node.ST_ORIFICE.depth",
            "node.ST_ORIFICE.flood_vol_delta",
            "system.rainfall",
            "system.rainfall_past_15min",
            "system.flood_vol_delta",
            "system.time_sin",
            "system.time_cos",
        ],
        control_specs=[_continuous_target()],
        log_spec=["system.rainfall_past_60min"],
    )

    assert env.past_rain_windows_min == [15, 60]


def test_swmm_gym_rejects_invalid_episode_artifact_mode(swmm_test_inp) -> None:
    # Artifact persistence mode should be limited to none/summary/full.
    with pytest.raises(
        ValueError,
        match="episode_artifact_mode must be 'none', 'summary', or 'full'",
    ):
        SwmmGym(
            inp_path=str(swmm_test_inp),
            observation_spec=_observation_spec(),
            control_specs=[_continuous_target()],
            episode_artifact_mode="debug",  # type: ignore[arg-type]
        )


def test_swmm_gym_rejects_invalid_full_artifact_sampling_interval(swmm_test_inp) -> None:
    # Full-artifact sampling cadence should require a positive episode interval.
    with pytest.raises(
        ValueError,
        match="full_artifacts_every_n_episodes must be >= 1",
    ):
        SwmmGym(
            inp_path=str(swmm_test_inp),
            observation_spec=_observation_spec(),
            control_specs=[_continuous_target()],
            episode_artifact_mode="summary",
            full_artifacts_every_n_episodes=0,
        )


def test_swmm_gym_rejects_invalid_signal_reference(swmm_test_inp) -> None:
    # Generalized signal refs should fail fast when the reference syntax is invalid.
    with pytest.raises(ValueError, match="must start with node/link/raingage/system"):
        SwmmGym(
            inp_path=str(swmm_test_inp),
            observation_spec=_observation_spec(),
            control_specs=[_continuous_target()],
            reward_signal_refs=["asset.V1.flow"],
        )


def test_swmm_gym_rejects_invalid_control_spec_action_mode(swmm_test_inp) -> None:
    # Control-spec action modes should be limited to the supported families.
    with pytest.raises(ValueError, match="control spec action_mode must be continuous/binary/discrete"):
        SwmmGym(
            inp_path=str(swmm_test_inp),
            observation_spec=_observation_spec(),
            control_specs=[
                ControlSpec(
                    asset_type="orifice",
                    target_name="OR_SETTING",
                    control_field="setting",
                    action_mode="categorical",
                )
            ],
        )


def test_swmm_gym_requires_discrete_steps_for_discrete_mode(swmm_test_inp) -> None:
    # Derived discrete target grids should require at least two setpoints.
    with pytest.raises(ValueError, match="discrete_steps must be >= 2"):
        SwmmGym(
            inp_path=str(swmm_test_inp),
            observation_spec=_observation_spec(),
            control_specs=[
                ControlSpec(
                    asset_type="orifice",
                    target_name="OR_SETTING",
                    control_field="setting",
                    action_mode="discrete",
                    bounds=(0.0, 1.0),
                )
            ],
            discrete_steps=1,
        )


def test_swmm_gym_rejects_unsupported_control_spec_kind(swmm_test_inp) -> None:
    # Unsupported asset/control-field combinations should fail during init.
    with pytest.raises(ValueError, match="Unsupported control kind"):
        SwmmGym(
            inp_path=str(swmm_test_inp),
            observation_spec=_observation_spec(),
            control_specs=[
                ControlSpec(
                    asset_type="junction",  # type: ignore[arg-type]
                    target_name="OR_SETTING",
                    control_field="setting",
                    action_mode="continuous",
                )
            ],
        )


def test_swmm_gym_requires_explicit_discrete_values_for_unbounded_target(swmm_test_inp) -> None:
    # Unbounded discrete specs should require explicit native discrete values.
    with pytest.raises(ValueError, match="Discrete control specs require explicit discrete_values or finite bounds"):
        SwmmGym(
            inp_path=str(swmm_test_inp),
            observation_spec=_observation_spec(),
            control_specs=[
                ControlSpec(
                    asset_type="pump",
                    target_name="P_SETTING",
                    control_field="setting",
                    action_mode="discrete",
                )
            ],
        )


def test_swmm_gym_start_simulation_uses_configured_hotstart(
    swmm_test_inp,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = SwmmGym(
        inp_path=str(swmm_test_inp),
        hotstart_path=str(tmp_path / "episode.hsf"),
        observation_spec=_observation_spec(),
        control_specs=[_continuous_target()],
    )

    class FakeSimulation:
        def __init__(self, inp_path, reportfile=None, outputfile=None):
            self.inp_path = inp_path
            self.reportfile = reportfile
            self.outputfile = outputfile
            self.hotstart_used = None
            self.step_advance_calls: list[int] = []
            self.started = False

        def use_hotstart(self, hotstart_path):
            self.hotstart_used = hotstart_path

        def step_advance(self, seconds: int) -> None:
            self.step_advance_calls.append(seconds)

        def start(self) -> None:
            self.started = True

        def close(self) -> None:
            pass

    monkeypatch.setattr(
        swmm_gym_module,
        "bind_runtime_swmm_artifacts",
        lambda *_args, **_kwargs: (str(tmp_path / "episode.rpt"), str(tmp_path / "episode.out")),
    )
    monkeypatch.setattr(swmm_gym_module, "Simulation", FakeSimulation)
    monkeypatch.setattr(
        swmm_gym_module,
        "Nodes",
        lambda _sim: [SimpleNamespace(nodeid="ST_ORIFICE")],
    )
    monkeypatch.setattr(swmm_gym_module, "Links", lambda _sim: {})
    monkeypatch.setattr(swmm_gym_module, "Subcatchments", lambda _sim: [])
    monkeypatch.setattr(swmm_gym_module, "SystemStats", lambda _sim: object())

    try:
        env._start_simulation(str(swmm_test_inp), env.hotstart_path)
        assert env._sim is not None
        assert env._sim.inp_path == str(swmm_test_inp)
        assert env._sim.hotstart_used == str(tmp_path / "episode.hsf")
        assert env._sim.step_advance_calls == [env.control_interval_sec]
        assert env._sim.started is True
    finally:
        env.close()


def test_swmm_gym_reset_wraps_swmm_start_failure_with_context(
    swmm_test_inp,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = SwmmGym(
        inp_path=str(swmm_test_inp),
        observation_spec=_observation_spec(),
        control_specs=[_continuous_target()],
    )

    report_path = tmp_path / "episode.rpt"
    output_path = tmp_path / "episode.out"

    class FailingSimulation:
        def __init__(self, inp_path, reportfile=None, outputfile=None):
            Path(reportfile).write_text(
                "SWMM report header\nERROR 317: cannot open rainfall file\n",
                encoding="utf-8",
            )
            raise RuntimeError("ERROR 200: one or more errors in input file.")

    monkeypatch.setattr(
        swmm_gym_module,
        "bind_runtime_swmm_artifacts",
        lambda *_args, **_kwargs: (str(report_path), str(output_path)),
    )
    monkeypatch.setattr(swmm_gym_module, "Simulation", FailingSimulation)

    try:
        with pytest.raises(SwmmSimulationStartError) as exc_info:
            env.reset()
        exc = exc_info.value
        assert exc.phase == "simulation_start"
        assert "Failed to start SWMM simulation." in str(exc)
        assert f"input: {swmm_test_inp}" in str(exc)
        assert f"report: {report_path}" in str(exc)
        assert "cause: RuntimeError: ERROR 200: one or more errors in input file." in str(exc)
        assert "report_tail:" in str(exc)
        assert "ERROR 317: cannot open rainfall file" in str(exc)
        assert isinstance(exc.__cause__, RuntimeError)
    finally:
        env.close()
