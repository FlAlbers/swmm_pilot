from __future__ import annotations

"""Integration tests for env-native CSV and NPZ logging outputs.

These tests cover the artifact layout and recorded action/observation fields
produced by `SwmmGym` when detailed logging is enabled.
"""

import csv
import os
import shutil

import numpy as np
import pytest

from swmm_pilot.env.swmm_gym import ControlSpec, SwmmGym, _fs_path


@pytest.mark.integration
def test_swmm_gym_reset_and_step_continue_when_progress_file_is_locked(swmm_test_inp, tmp_path, monkeypatch) -> None:
    status_dir = tmp_path / "runtime_status"
    original_replace = os.replace
    denied_paths = []

    def deny_heartbeat_replace(source, destination, *args, **kwargs):
        if os.path.basename(destination) == "w0_env0.json":
            denied_paths.append(destination)
            raise PermissionError(13, "Access is denied", destination)
        return original_replace(source, destination, *args, **kwargs)

    monkeypatch.setattr(os, "replace", deny_heartbeat_replace)
    env = SwmmGym(
        inp_path=str(swmm_test_inp),
        observation_spec=["node.ST_ORIFICE.depth"],
        control_specs=[
            ControlSpec(
                asset_type="orifice", target_name="OR_SETTING", control_field="setting",
                action_mode="continuous", bounds=(0.0, 1.0),
            ),
        ],
        worker_index=0,
        env_index=0,
        control_interval_sec=300,
        episode_artifact_mode="none",
        progress_status_dir=str(status_dir),
        progress_heartbeat_interval_s=0.0,
    )
    try:
        _, initial = env.reset(seed=7)
        _, _, terminated, truncated, step = env.step(np.array([0.5], dtype=np.float32))
        assert len(denied_paths) == 2
        assert step["swmm_time"] > initial["swmm_time"]
        assert not terminated and not truncated
        assert list(status_dir.iterdir()) == []
    finally:
        env.close()


@pytest.mark.integration
def test_swmm_gym_creates_log_parent_when_opening_step_log(swmm_test_inp, tmp_path) -> None:
    # Ray worker artifact directories can be absent when an episode reset opens
    # its CSV summary log, so the concrete file parent must be created at write time.
    env = SwmmGym(
        inp_path=str(swmm_test_inp),
        observation_spec=["node.ST_ORIFICE.depth", "system.rainfall"],
        control_specs=[
            ControlSpec(
                asset_type="orifice",
                target_name="OR_SETTING",
                control_field="setting",
                action_mode="continuous",
                bounds=(0.0, 1.0),
            )
        ],
        episode_artifact_mode="full",
    )
    try:
        log_path = tmp_path / "ray" / "driver_artifacts" / "worker1_env0_ep1.csv"
        env._open_step_log(str(log_path))
        assert log_path.exists()
    finally:
        env.close()


@pytest.mark.integration
def test_swmm_gym_can_open_long_windows_style_artifact_path(swmm_test_inp, tmp_path) -> None:
    # Ray trial artifact paths on Windows can exceed MAX_PATH once the episode
    # filename is appended, so logging must use long-path-safe file operations.
    env = SwmmGym(
        inp_path=str(swmm_test_inp),
        observation_spec=["node.ST_ORIFICE.depth", "system.rainfall"],
        control_specs=[
            ControlSpec(
                asset_type="orifice",
                target_name="OR_SETTING",
                control_field="setting",
                action_mode="continuous",
                bounds=(0.0, 1.0),
            )
        ],
        episode_artifact_mode="full",
    )
    try:
        long_root = tmp_path / "longpath"
        long_dir = long_root
        for index in range(24):
            long_dir = long_dir / f"segment{index:02d}"
        log_path = long_dir / "w10_env0_ep10_train_20001206_009.csv"

        assert len(str(log_path)) > 260
        env._open_step_log(str(log_path))
        assert os.path.exists(_fs_path(str(log_path)))
    finally:
        env.close()
        if "long_root" in locals():
            shutil.rmtree(_fs_path(str(long_root)), ignore_errors=True)


@pytest.mark.integration
def test_swmm_gym_writes_expected_csv_and_npz_logs(swmm_test_inp, tmp_path) -> None:
    # Exercise env-native artifact outputs driven by episode_artifact_mode/log_spec.
    observation_spec = [
        "node.ST_ORIFICE.depth",
        "node.ST_ORIFICE.flood_vol_delta",
        "link.OR_SETTING.flow",
        "system.rainfall",
        "system.flood_vol_delta",
        "system.time_sin",
        "system.time_cos",
    ]
    log_spec = [
        "node.ST_ORIFICE.depth",
        "link.OR_SETTING.flow",
        "system.flood_vol_total",
    ]

    env = SwmmGym(
        inp_path=str(swmm_test_inp),
        observation_spec=observation_spec,
        log_spec=log_spec,
        control_specs=[
            ControlSpec(
                asset_type="orifice",
                target_name="OR_SETTING",
                control_field="setting",
                action_mode="continuous",
                bounds=(0.0, 1.0),
                label="primary_valve",
            )
        ],
        control_interval_sec=300,
        log_dir=str(tmp_path),
        episode_artifact_mode="full",
    )

    try:
        obs, info = env.reset()
        assert "observation_labels" in info
        observation_labels = info["observation_labels"]
        assert info["control_specs"][0]["asset_type"] == "orifice"
        assert info["log_labels"] == [
            "node.ST_ORIFICE.depth",
            "link.OR_SETTING.flow",
            "system.flood_vol_total",
        ]

        obs, reward, terminated, truncated, info = env.step([0.5])
        env.close()

        csv_files = list(tmp_path.glob("*.csv"))
        npz_files = list(tmp_path.glob("*.npz"))
        inp_copies = list(tmp_path.glob("*.inp"))
        rpt_files = list(tmp_path.glob("*.rpt"))
        out_files = list(tmp_path.glob("*.out"))

        assert len(csv_files) == 1
        assert len(npz_files) == 1
        assert len(inp_copies) == 1
        assert len(rpt_files) == 1
        assert len(out_files) == 1

        with csv_files[0].open(newline="", encoding="utf-8") as fp:
            rows = list(csv.DictReader(fp))
        assert len(rows) == 1
        row = rows[0]
        assert "raw_action" in row
        assert "decoded_action_0_OR_SETTING" in row
        assert "log_node.ST_ORIFICE.depth" in row
        assert "log_link.OR_SETTING.flow" in row
        assert "log_system.flood_vol_total" in row

        bundle = np.load(npz_files[0], allow_pickle=True)
        assert bundle["features"].shape[0] == 1
        assert list(bundle["observation_labels"]) == observation_labels
        assert list(bundle["actuator_ids"]) == ["OR_SETTING"]
        assert list(bundle["control_target_labels"]) == ["primary_valve"]

        print(
            "swmm_gym_logging_summary",
            {
                "reward": reward,
                "terminated": terminated,
                "truncated": truncated,
                "csv_path": str(csv_files[0]),
                "npz_path": str(npz_files[0]),
                "observation_count": len(obs),
            },
        )
    finally:
        env.close()


@pytest.mark.integration
def test_swmm_gym_logs_raw_action_and_decoded_action_when_continuous_input_is_clipped(
    swmm_test_inp,
    tmp_path,
) -> None:
    # Step logs should preserve the raw action while recording the clipped decoded value.
    env = SwmmGym(
        inp_path=str(swmm_test_inp),
        observation_spec=["node.ST_ORIFICE.depth", "system.rainfall"],
        control_specs=[
            ControlSpec(
                asset_type="orifice",
                target_name="OR_SETTING",
                control_field="setting",
                action_mode="continuous",
                bounds=(0.0, 1.0),
            )
        ],
        control_interval_sec=300,
        log_dir=str(tmp_path),
        episode_artifact_mode="full",
    )

    try:
        env.reset()
        env.step([2.5])
        env.close()

        csv_files = list(tmp_path.glob("*.csv"))
        assert len(csv_files) == 1

        with csv_files[0].open(newline="", encoding="utf-8") as fp:
            rows = list(csv.DictReader(fp))
        assert len(rows) == 1
        row = rows[0]
        assert row["raw_action"] == "[2.5]"
        assert float(row["decoded_action_0_OR_SETTING"]) == pytest.approx(1.0)
    finally:
        env.close()
