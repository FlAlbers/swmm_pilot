from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from swmm_pilot.reporting import write_run_manifest
from swmm_pilot.webapi import app as webapi_app
from swmm_pilot.webapi.services.comparison_service import build_run_comparison
from swmm_pilot.webapi.services.run_index import get_experiment_detail, list_experiments, list_runs
from swmm_pilot.webapi.services.run_reader import load_run_overview


def test_webapi_run_index_groups_runs_by_experiment(tmp_path: Path) -> None:
    run_a = tmp_path / "runs" / "exp_a" / "run_one"
    run_b = tmp_path / "runs" / "exp_a" / "run_two"
    run_a.mkdir(parents=True)
    run_b.mkdir(parents=True)
    (run_a / "progress.csv").write_text("training_iteration\n3\n", encoding="utf-8")
    (run_b / "progress.csv").write_text("training_iteration\n5\n", encoding="utf-8")
    (run_a / "report").mkdir()
    (run_a / "report" / "report.md").write_text("# report", encoding="utf-8")

    write_run_manifest(
        run_a,
        algorithm="RLlib PPO",
        run_type="rllib_ppo",
        experiment_id="exp_a",
        run_id="run_one",
        framework="torch",
        training={"training_iterations": 40},
    )
    write_run_manifest(
        run_b,
        algorithm="RLlib SAC",
        run_type="rllib_sac",
        experiment_id="exp_a",
        run_id="run_two",
        framework="torch",
        training={"training_iterations": 50},
    )

    runs = list_runs((tmp_path / "runs",))
    experiments = list_experiments((tmp_path / "runs",))
    detail = get_experiment_detail("exp_a", (tmp_path / "runs",))

    assert [item.run_id for item in runs] == ["run_one", "run_two"]
    assert experiments[0].experiment_id == "exp_a"
    assert experiments[0].run_count == 2
    assert experiments[0].algorithms == ["RLlib PPO", "RLlib SAC"]
    assert detail.run_ids == ["run_one", "run_two"]


def test_webapi_run_comparison_collects_shared_events_and_viewer_artifacts(tmp_path: Path) -> None:
    run_a = tmp_path / "runs" / "exp_a" / "run_one"
    run_b = tmp_path / "runs" / "exp_a" / "run_two"
    for run_root in (run_a, run_b):
        (run_root / "artifacts" / "eval").mkdir(parents=True)
        write_run_manifest(
            run_root,
            algorithm="RLlib PPO",
            run_type="rllib_ppo",
            experiment_id="exp_a",
            run_id=run_root.name,
            framework="torch",
            training={"training_iterations": 20},
        )

    (run_a / "artifacts" / "eval" / "storm_a.csv").write_text("swmm_time,total_flood_vol\n", encoding="utf-8")
    (run_b / "artifacts" / "eval" / "storm_a.csv").write_text("swmm_time,total_flood_vol\n", encoding="utf-8")
    (run_a / "artifacts" / "eval" / "episode_001.out").write_text("", encoding="utf-8")
    (run_a / "artifacts" / "eval" / "episode_001.inp").write_text("", encoding="utf-8")
    (run_a / "artifacts" / "eval" / "episode_001.csv").write_text("swmm_time,total_flood_vol\n", encoding="utf-8")

    comparison = build_run_comparison(
        [
            (load_run_overview(run_a), run_a),
            (load_run_overview(run_b), run_b),
        ]
    )

    assert comparison.run_ids == ["run_one", "run_two"]
    assert comparison.shared_event_ids == ["storm_a"]
    assert comparison.compared_runs[0].viewer_artifacts[0].phase == "eval"
    assert comparison.compared_runs[1].events[0].event_id == "storm_a"


def test_webapi_run_comparison_normalizes_eval_event_ids_by_timestamp(tmp_path: Path) -> None:
    run_a = tmp_path / "runs" / "exp_a" / "run_one"
    run_b = tmp_path / "runs" / "exp_a" / "run_two"
    for run_root in (run_a, run_b):
        (run_root / "artifacts" / "eval").mkdir(parents=True)
        write_run_manifest(
            run_root,
            algorithm="RLlib PPO",
            run_type="rllib_ppo",
            experiment_id="exp_a",
            run_id=run_root.name,
            framework="torch",
            training={"training_iterations": 20},
        )

    (run_a / "artifacts" / "eval" / "iter10_eval_20000510_1100_ep001.csv").write_text(
        "swmm_time,total_flood_vol\n",
        encoding="utf-8",
    )
    (run_b / "artifacts" / "eval" / "astlingen_20000510_1100.csv").write_text(
        "swmm_time,total_flood_vol\n",
        encoding="utf-8",
    )

    comparison = build_run_comparison(
        [
            (load_run_overview(run_a), run_a),
            (load_run_overview(run_b), run_b),
        ]
    )

    assert comparison.shared_event_ids == ["20000510_1100"]


def test_webui_packaged_app_serves_static_index(monkeypatch, tmp_path: Path) -> None:
    static_root = tmp_path / "webui_static"
    static_root.mkdir()
    (static_root / "index.html").write_text("<html><body>webui ok</body></html>", encoding="utf-8")

    monkeypatch.setattr(webapi_app, "_webui_static_root", lambda: static_root)
    monkeypatch.setattr(webapi_app, "_webui_index_path", lambda: static_root / "index.html")

    client = TestClient(webapi_app.build_packaged_app())
    response = client.get("/")

    assert response.status_code == 200
    assert "webui ok" in response.text
