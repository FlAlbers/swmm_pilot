from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from swmm_pilot.env.support.artifacts import (
    ACTIVE_EVALUATION_ITERATION_FILENAME,
    CURRENT_ITERATION_FILENAME,
    EpisodeLogState,
    configure_episode_logging,
    remove_persistent_episode_artifact_bundle,
    write_progress_status,
)
from swmm_pilot.training.rllib_runtime import build_phase_env_runtime_defaults


def test_progress_status_keeps_last_snapshot_when_replacement_is_denied(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    status_path = tmp_path / "status" / "w2_env0.json"
    write_progress_status(str(status_path), {"step_count": 1})

    def deny_replace(source, destination):
        assert json.loads(Path(source).read_text(encoding="utf-8")) == {"step_count": 2}
        raise PermissionError(13, "Access is denied", destination)

    with monkeypatch.context() as scoped:
        scoped.setattr(os, "replace", deny_replace)
        write_progress_status(str(status_path), {"step_count": 2})

    assert json.loads(status_path.read_text(encoding="utf-8")) == {"step_count": 1}
    assert list(status_path.parent.iterdir()) == [status_path]

    write_progress_status(str(status_path), {"step_count": 3})
    assert json.loads(status_path.read_text(encoding="utf-8")) == {"step_count": 3}


def test_build_phase_env_runtime_defaults_sets_runtime_phase(tmp_path: Path) -> None:
    defaults = build_phase_env_runtime_defaults(
        trial_dir=str(tmp_path / "trial"),
        phase="eval",
    )

    assert defaults["runtime_phase"] == "eval"
    assert str(defaults["log_dir"]).endswith("artifacts\\eval") or str(defaults["log_dir"]).endswith("artifacts/eval")


def test_configure_episode_logging_skips_unscheduled_eval_episode(tmp_path: Path) -> None:
    log_dir = tmp_path / "eval"
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / CURRENT_ITERATION_FILENAME).write_text("6", encoding="utf-8")

    log_state = EpisodeLogState()
    configure_episode_logging(
        log_state,
        log_dir=str(log_dir),
        episode_artifact_mode="full",
        runtime_phase="eval",
        full_artifacts_every_n_episodes=None,
        episode_count=1,
        worker_index=1,
        env_index=0,
        event_id="astlingen_20001027_1355",
        fieldnames=("step",),
    )

    assert log_state.write_csv is False
    assert log_state.write_arrays is False
    assert log_state.base_path is None
    assert list(log_dir.glob("*.csv")) == []


def test_configure_episode_logging_writes_only_for_active_eval_iteration(tmp_path: Path) -> None:
    log_dir = tmp_path / "eval"
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / CURRENT_ITERATION_FILENAME).write_text("5", encoding="utf-8")
    (log_dir / ACTIVE_EVALUATION_ITERATION_FILENAME).write_text("5", encoding="utf-8")

    log_state = EpisodeLogState()
    configure_episode_logging(
        log_state,
        log_dir=str(log_dir),
        episode_artifact_mode="full",
        runtime_phase="eval",
        full_artifacts_every_n_episodes=None,
        episode_count=1,
        worker_index=1,
        env_index=0,
        event_id="astlingen_20001027_1355",
        fieldnames=("step",),
    )

    try:
        assert log_state.write_csv is True
        assert log_state.write_arrays is True
        assert log_state.base_path is not None
        assert Path(f"{log_state.base_path}.csv").exists()
        csv_name = Path(f"{log_state.base_path}.csv").name
        assert csv_name.startswith("iter0005_w1_env0_")
        assert "astlingen_20001027_1355" in csv_name
    finally:
        if log_state.fp is not None:
            log_state.fp.close()


def test_configure_episode_logging_summary_mode_writes_csv_without_full_bundle(
    tmp_path: Path,
) -> None:
    log_state = EpisodeLogState()
    configure_episode_logging(
        log_state,
        log_dir=str(tmp_path),
        episode_artifact_mode="summary",
        runtime_phase="train",
        full_artifacts_every_n_episodes=None,
        episode_count=1,
        worker_index=0,
        env_index=0,
        event_id="event_001",
        fieldnames=("step",),
    )

    try:
        assert log_state.write_csv is True
        assert log_state.write_arrays is False
        assert log_state.base_path is not None
        assert Path(f"{log_state.base_path}.csv").exists()
    finally:
        if log_state.fp is not None:
            log_state.fp.close()


def test_configure_episode_logging_none_mode_disables_episode_artifacts(
    tmp_path: Path,
) -> None:
    log_state = EpisodeLogState()
    configure_episode_logging(
        log_state,
        log_dir=str(tmp_path),
        episode_artifact_mode="none",
        runtime_phase="train",
        full_artifacts_every_n_episodes=1,
        episode_count=1,
        worker_index=0,
        env_index=0,
        event_id="event_001",
        fieldnames=("step",),
    )

    assert log_state.write_csv is False
    assert log_state.write_arrays is False
    assert log_state.base_path is None


def test_remove_persistent_episode_artifact_bundle_removes_zero_step_files(
    tmp_path: Path,
) -> None:
    base_path = tmp_path / "iter0005_w2_env0_ep000002_event"
    for suffix in (".csv", ".npz", ".inp", "_r.inp", ".rpt", ".out"):
        Path(f"{base_path}{suffix}").write_text("artifact", encoding="utf-8")

    remove_persistent_episode_artifact_bundle(str(base_path))

    assert not any(tmp_path.iterdir())


def test_configure_episode_logging_skips_duplicate_eval_artifact(
    tmp_path: Path,
) -> None:
    log_dir = tmp_path / "eval"
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / CURRENT_ITERATION_FILENAME).write_text("5", encoding="utf-8")
    (log_dir / ACTIVE_EVALUATION_ITERATION_FILENAME).write_text("5", encoding="utf-8")
    existing = log_dir / "iter0005_w1_env0_astlingen_20001027_1355.csv"
    existing.write_text("step\n1\n", encoding="utf-8")

    log_state = EpisodeLogState()
    configure_episode_logging(
        log_state,
        log_dir=str(log_dir),
        episode_artifact_mode="full",
        runtime_phase="eval",
        full_artifacts_every_n_episodes=None,
        episode_count=2,
        worker_index=1,
        env_index=0,
        event_id="astlingen_20001027_1355",
        fieldnames=("step",),
    )

    assert log_state.write_csv is False
    assert log_state.write_arrays is False
    assert log_state.base_path is None
    assert existing.read_text(encoding="utf-8") == "step\n1\n"
