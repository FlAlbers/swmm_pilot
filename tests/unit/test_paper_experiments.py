"""Validate the curated paper definitions without simulations or training."""

from dataclasses import asdict
from io import BytesIO
import json
from pathlib import Path
import pickle
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from experiments.paper import configuration
from experiments.paper.assets import canonical_input_hash
from experiments.paper.compare import comparison_table
from experiments.paper.execution import CheckpointPolicy, summarize_steps
from swmm_pilot.env.signal_registry import observation_spec_rows
from swmm_pilot.scenario_tools import Scenario


def test_paper_selection_reads_validation_missing_from_csv_header(tmp_path):
    from experiments.paper.select_checkpoint import validation_history

    metric = "val/metric/cso_volume"
    (tmp_path / "progress.csv").write_text("training_iteration,train/metric/cso_volume\n1,100\n")
    records = [{"training_iteration": 1, "train/metric/cso_volume": 100}, {"training_iteration": 5, metric: 42}]
    (tmp_path / "result.json").write_text("\n".join(map(json.dumps, records)))
    assert validation_history(tmp_path, metric).to_dict("records") == [records[1]]


@pytest.fixture
def paper_trial(tmp_path):
    root = tmp_path / "trial"
    (root / "scenario").mkdir(parents=True)
    (root / "artifacts/eval").mkdir(parents=True)
    event = {
        "event_id": "validation_storm",
        "input_overrides": {"options": {
            "START_DATE": "01/01/2000", "START_TIME": "00:00:00",
            "END_DATE": "01/01/2000", "END_TIME": "00:05:00",
        }},
    }
    (root / "scenario/eval_events.json").write_text(json.dumps({"events": [event]}))
    (root / "run_manifest.json").write_text(json.dumps({"env_config": {"control_interval_sec": 300}}))

    records = []
    for index, (iteration, volume) in enumerate(((5, 42), (10, 42), (15, 50))):
        records.append({"training_iteration": iteration, "val/metric/cso_volume": volume})
        checkpoint = root / f"checkpoint_{index:06}"
        checkpoint.mkdir()
        (checkpoint / "algorithm_state.pkl").write_bytes(pickle.dumps({"training_iteration": iteration}))
        (root / f"artifacts/eval/iter{iteration:04}_w1_env0_validation_storm.csv").write_text(
            "swmm_time,terminated,truncated\n2000-01-01 00:05:00,True,False\n",
        )
    (root / "result.json").write_text("\n".join(map(json.dumps, records)))
    return root


def test_paper_checkpoint_defaults_to_best_validation_and_accepts_override(paper_trial):
    from experiments.paper.select_checkpoint import SELECTION_FILENAME, select_checkpoint

    default = select_checkpoint(paper_trial)
    assert default["iteration"] == 5
    override = select_checkpoint(paper_trial, iteration=15)
    assert override["iteration"] == 15
    assert override["rule"] == "explicit validation iteration"
    assert override == json.loads((paper_trial / SELECTION_FILENAME).read_text())
    with pytest.raises(ValueError, match="No finite validation result"):
        select_checkpoint(paper_trial, iteration=7)


@pytest.mark.parametrize("workspace_option", [None, "custom"])
def test_paper_train_saves_selection_on_completion(monkeypatch, tmp_path, paper_trial, workspace_option):
    from experiments.paper import train
    from experiments.paper.select_checkpoint import SELECTION_FILENAME
    from swmm_pilot.training import runtime

    input_path = tmp_path / "mock.inp"
    input_path.touch()
    run_id = "training_paper_astlingen_ppo"
    args = ["train", "astlingen_ppo", "--input", str(input_path), "--run-id", run_id]
    if workspace_option is not None:
        args.extend(["--workspace", workspace_option])
    expected_workspace = tmp_path / (workspace_option or ".")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(train, "verify_assets", lambda *args: None)
    monkeypatch.setattr(train, "runtime_provenance", lambda *args: {"git_commit": "mock"})

    def build_training_spec(*args, workspace, **kwargs):
        assert workspace == expected_workspace
        return SimpleNamespace(run=SimpleNamespace(resolved_output_root=workspace / "runs"))

    monkeypatch.setattr(train, "build_training_spec", build_training_spec)
    monkeypatch.setattr(runtime, "run_training_entrypoint", lambda *args, **kwargs: (None, [SimpleNamespace(path=str(paper_trial))]))

    train.main()

    record = json.loads((paper_trial / SELECTION_FILENAME).read_text())
    assert record["iteration"] == 5
    assert record["test_results_used"] is False
    assert (expected_workspace / "runs/provenance" / f"{run_id}.json").is_file()


@pytest.mark.parametrize("selector", ["default", "--training-run-id", "--trial"])
def test_paper_evaluation_uses_trial_selection(monkeypatch, tmp_path, paper_trial, selector):
    from experiments.paper import evaluate
    from experiments.paper.select_checkpoint import select_checkpoint

    experiment_id = "Paper_astlingen_sac"
    experiment_dir = tmp_path / "runs" / experiment_id
    experiment_dir.mkdir(parents=True)
    run_id = "sac_retry" if selector == "--training-run-id" else "training_paper_astlingen_sac"
    trial = paper_trial.rename(experiment_dir / f"{run_id}_b1234_00000")
    selection = select_checkpoint(trial, iteration=15)
    manifest_path = trial / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.update(experiment_id=experiment_id, run_id=run_id, metadata={"action_delta_penalty_weight": 0.0})
    manifest_path.write_text(json.dumps(manifest))
    other_trial = experiment_dir / f"{run_id}_extra_c1234_00000"
    other_trial.mkdir()
    (other_trial / "run_manifest.json").write_text(json.dumps({**manifest, "run_id": f"{run_id}_extra"}))

    monkeypatch.chdir(tmp_path)
    args = ["evaluate", "astlingen_sac", "--input", "model.inp", "--run-id", "Paper_test_astlingen_sac", "--validation-selected"]
    if selector == "--trial":
        args.extend(["--trial", str(trial)])
    elif selector == "--training-run-id":
        args.extend(["--training-run-id", run_id])
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(evaluate, "verify_assets", lambda *args: None)

    def execute(preset, **kwargs):
        assert preset == "astlingen_sac"
        assert kwargs["workspace"] == tmp_path
        assert kwargs["policy"].checkpoint == Path(selection["checkpoint"])
        assert kwargs["split"] == "test"
        assert kwargs["selected_on_validation"] is True
        return trial

    monkeypatch.setattr(evaluate, "execute", execute)
    evaluate.main()


@pytest.mark.parametrize(("weights", "message"), [
    ([], "found 0"),
    ([0.0, 0.0], "found 2"),
    ([5.0], "recorded action penalty"),
])
def test_paper_training_trial_lookup_rejects_missing_ambiguous_and_mismatched_runs(tmp_path, weights, message):
    from experiments.paper.evaluate import resolve_training_trial

    experiment_id = "Paper_astlingen_sac"
    run_id = "training_paper_astlingen_sac"
    for index, weight in enumerate(weights):
        trial = tmp_path / "runs" / experiment_id / f"{run_id}_{index:05d}_00000"
        trial.mkdir(parents=True)
        manifest = {"experiment_id": experiment_id, "run_id": run_id, "metadata": {"action_delta_penalty_weight": weight}}
        (trial / "run_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=message):
        resolve_training_trial("astlingen_sac", tmp_path, run_id, action_penalty=None)


@pytest.fixture
def paper_scenario_builders(monkeypatch):
    def build(**kwargs):
        return Scenario(
            inp_path=kwargs["base_input_file"],
            observation_spec=kwargs["observation_spec"],
            control_specs=kwargs["control_specs"],
            train_events=kwargs["train_events"],
            eval_events=kwargs["eval_events"],
            metrics=kwargs["metrics"],
            metric_reward=kwargs["metric_reward"],
            metadata=kwargs["metadata"],
            env_options=kwargs["env_options"],
            control_interval_sec=kwargs["control_interval_sec"],
        )
    monkeypatch.setattr(configuration, "build_astlingen_scenario", build)
    monkeypatch.setattr(configuration, "build_bellinge_scenario", build)


@pytest.mark.parametrize("name", configuration.PRESET_NAMES)
def test_paper_split_is_disjoint_and_has_original_windows(name):
    frozen = configuration.load_split(name)
    splits = frozen["splits"]
    expected_train, expected_val, expected_test = (50, 5, 0) if name == "bellinge_ppo" else (100, 20, 19)
    for split, count in (("train", expected_train), ("validation", expected_val), ("test", expected_test)):
        assert len(splits[split]) == count
        assert len(set(splits[split])) == count
    assert not set(splits["train"]) & set(splits["validation"])
    assert not set(splits["test"]) & (set(splits["train"]) | set(splits["validation"]))
    for event in configuration.event_specs(name, "train", Path("portable/model.inp")):
        assert event.base_input_file == Path("portable/model.inp")
        assert event.overrides == frozen["events"][event.event_id]["input_overrides"]


@pytest.mark.parametrize("name", configuration.PRESET_NAMES)
def test_paper_observation_order_and_scaling_match_recorded_rows(name):
    assert observation_spec_rows(configuration.observation_spec(name)) == configuration.load_preset(name)["observation_spec_rows"]


@pytest.mark.parametrize("name", configuration.PRESET_NAMES)
def test_paper_training_events_use_stripped_runtime_model(name, monkeypatch, tmp_path):
    derived_input = tmp_path / "generated/agent_control.inp"
    def build(**kwargs):
        return Scenario(
            inp_path=derived_input,
            train_events=kwargs["train_events"],
            eval_events=kwargs["eval_events"],
        )
    monkeypatch.setattr(configuration, "build_astlingen_scenario", build)
    monkeypatch.setattr(configuration, "build_bellinge_scenario", build)
    scenario = configuration.build_scenario(name, input_path=tmp_path / "original_with_rules.inp", workspace=tmp_path)
    assert all(event.base_input_file == derived_input for event in (*scenario.train_events, *scenario.eval_events))


@pytest.mark.parametrize("name", configuration.PRESET_NAMES)
def test_paper_training_uses_saved_budget_topology_and_metrics(name, paper_scenario_builders, tmp_path):
    spec = configuration.build_training_spec(name, input_path=tmp_path / "model.inp", workspace=tmp_path, run_id="test")
    preset = configuration.load_preset(name)
    assert spec.run.resolved_output_root == tmp_path / "runs"
    if name == "bellinge_ppo":
        assert spec.scenario.build_env_config()["log_spec"] == [
            "link.G71F68Yout1.flow", "link.G71F68Yp1.flow", "system.routing_stats.flooding",
        ]
    assert spec.seed == 777
    assert spec.max_env_steps == 500000
    assert spec.topology.num_remote_workers == 10
    assert spec.evaluation.num_env_runners == 5
    assert spec.evaluation.duration == (5 if name == "bellinge_ppo" else 20)
    assert len(spec.scenario.control_specs) == (2 if name == "bellinge_ppo" else 4)
    assert spec.evaluation.interval == (20 if name == "astlingen_sac" else 5)
    assert not spec.sampling.preserve_episodes
    assert spec.checkpointing.num_to_keep is None
    assert spec.tracking.tracking_uri is None
    assert spec.tracking.tracking_experiment is None
    assert [asdict(metric) for metric in spec.scenario.metrics] == [
        {"signal": {**row["signal"], "sources": tuple(row["signal"]["sources"]), "tags": tuple(row["signal"]["tags"])}, "exposure": row["exposure"]}
        for row in preset["metric_specs"]
    ]


@pytest.mark.parametrize("name", configuration.PRESET_NAMES)
def test_paper_native_models_and_deterministic_actions(name, paper_scenario_builders, tmp_path):
    pytest.importorskip("ray.rllib")
    import gymnasium as gym
    import torch
    from ray.rllib.core import DEFAULT_MODULE_ID
    from swmm_pilot.training import compile_training_spec
    from swmm_pilot.training.rllib_algo_ppo import build_rllib_ppo_config
    from swmm_pilot.training.rllib_algo_sac import build_rllib_sac_config

    spec = configuration.build_training_spec(name, input_path=tmp_path / "model.inp", workspace=tmp_path, run_id="native")
    runtime = compile_training_spec(spec)
    builder = build_rllib_sac_config if name == "astlingen_sac" else build_rllib_ppo_config
    config = builder(runtime, str(tmp_path / "trial"))
    count = len(spec.scenario.observation_spec)
    action_space = gym.spaces.Discrete(81) if name == "astlingen_sac" else gym.spaces.MultiDiscrete([2, 2] if name == "bellinge_ppo" else [3, 3, 3, 3])
    module = config.get_rl_module_spec(spaces={DEFAULT_MODULE_ID: (gym.spaces.Box(-2.0, 2.0, (count,)), action_space)}, inference_only=False).build()
    if name == "astlingen_sac":
        for encoder in (module.pi_encoder, module.qf_encoder, module.qf_twin_encoder):
            assert [(layer.in_features, layer.out_features) for layer in encoder.modules() if isinstance(layer, torch.nn.Linear)] == [(32, 256), (256, 256)]
            assert sum(isinstance(layer, torch.nn.Tanh) for layer in encoder.modules()) == 2
    policy = CheckpointPolicy(tmp_path / "not_loaded")
    policy._module = module
    module.eval()
    environment = SimpleNamespace(action_space=action_space)
    first = policy(environment, np.zeros(count, dtype=np.float32), {}, 0)
    second = policy(environment, np.zeros(count, dtype=np.float32), {}, 1)
    assert action_space.contains(first)
    np.testing.assert_array_equal(first, second)


def test_paper_metric_reconstruction_uses_elapsed_seconds_and_counter_deltas():
    frame = pd.DataFrame({"swmm_time": ["2000-01-01 00:05:00", "2000-01-01 00:10:00"], "terminated": [False, True], "truncated": False, "log_rate": [1.0, 2.0], "log_volume": [2.0, 5.0], "decoded_action_0_V2": [0.0, 1.0]})
    event = {"input_overrides": {"options": {"START_DATE": "01/01/2000", "START_TIME": "00:00:00", "END_DATE": "01/01/2000", "END_TIME": "00:10:00"}}}
    metrics = [{"signal": {"name": name, "sources": [source], "time_transform": transform, "aggregation": "sum", "negative_handling": "clamp_zero"}} for name, source, transform in (("rate_volume", "rate", "integral"), ("counter_volume", "volume", "delta"))]
    assert summarize_steps(frame, event, metrics) == {"rate_volume": 900.0, "counter_volume": 5.0, "setting_changes": 1}
    frame.loc[0, "log_rate"] = np.nan
    with pytest.raises(ValueError, match="Nonfinite signal"):
        summarize_steps(frame, event, metrics)


def test_paper_metric_reconstruction_reports_the_expected_and_logged_end_times():
    frame = pd.DataFrame({"swmm_time": ["2000-01-01 00:05:00"]})
    event = {"input_overrides": {"options": {
        "START_DATE": "01/01/2000", "START_TIME": "00:00:00",
        "END_DATE": "01/01/2000", "END_TIME": "00:10:00",
    }}}
    with pytest.raises(ValueError, match=r"expected 2000-01-01 00:10:00, last logged 2000-01-01 00:05:00 \(1/2 control steps\)"):
        summarize_steps(frame, event, [])


@pytest.mark.parametrize("timestamps, truncated, error", [
    (["00:05:00", "00:09:59"], False, None),
    (["00:05:00", "00:09:58"], False, "last logged"),
    (["00:09:59"], False, "1 / 2 control steps"),
    (["00:05:00", "00:09:59"], True, "did not terminate normally"),
])
def test_paper_window_allows_one_second_only_for_completed_episodes(timestamps, truncated, error):
    from experiments.paper.episode_window import completed_step_durations

    frame = pd.DataFrame({
        "swmm_time": [f"2000-01-01 {timestamp}" for timestamp in timestamps],
        "terminated": [False] * (len(timestamps) - 1) + [True], "truncated": truncated,
    })
    event = {"input_overrides": {"options": {
        "START_DATE": "01/01/2000", "START_TIME": "00:00:00",
        "END_DATE": "01/01/2000", "END_TIME": "00:10:00",
    }}}
    if error:
        with pytest.raises(ValueError, match=error):
            completed_step_durations(frame, event, 300)
    else:
        assert completed_step_durations(frame, event, 300).tolist() == [300.0, 299.0]


def test_paper_input_fingerprint_ignores_only_locations_and_text_line_endings(tmp_path):
    first = tmp_path / "first.inp"
    second = tmp_path / "second.inp"
    first.write_bytes(b'RG FILE "C:\\data\\rain.dat"\r\nVALUE 5  \r\n')
    second.write_text('RG FILE "/other/data/rain.dat"\nVALUE 5\n')
    assert canonical_input_hash(first) == canonical_input_hash(second)
    second.write_text('RG FILE "/other/data/rain.dat"\nVALUE 6\n')
    assert canonical_input_hash(first) != canonical_input_hash(second)


def test_paper_astlingen_download_uses_pinned_revision(monkeypatch, tmp_path):
    from experiments.paper import assets
    from swmm_pilot.scenarios import astlingen_assets

    manifest = json.loads((configuration.PAPER_ROOT / "reference/assets.json").read_text(encoding="utf-8"))
    pinned = manifest["astlingen"]["upstream_commit"]
    assert len(pinned) == 40 and int(pinned, 16) > 0
    monkeypatch.setattr(sys, "argv", ["assets", "astlingen", "--download-astlingen", str(tmp_path)])
    monkeypatch.setattr(astlingen_assets, "ASTLINGEN_UPSTREAM_FILENAMES", ("Astlingen_SWMM.inp",))

    def fetch(request, *, timeout):
        assert request.full_url == f"https://raw.githubusercontent.com/open-toolbox/SWMM-Astlingen/{pinned}/Astlingen_SWMM.inp"
        return BytesIO(b"[OPTIONS]\nFLOW_UNITS CMS\n")

    def verify(preset, input_path):
        assert preset == "astlingen_ppo"
        assert input_path == tmp_path / "Astlingen_SWMM.inp"
        assert input_path.read_bytes() == b"[OPTIONS]\nFLOW_UNITS CMS\n"

    monkeypatch.setattr(astlingen_assets, "urlopen", fetch)
    monkeypatch.setattr(assets, "verify_assets", verify)
    assets.main()


@pytest.fixture
def bellinge_archive(monkeypatch, tmp_path):
    from experiments.paper import assets

    reference = dict(assets._asset_reference("bellinge"))
    model_name = reference["input_filename"]
    rain_name, = reference["files_sha256"]
    (tmp_path / model_name).write_text(f'RG FILE "{rain_name}"\n')
    (tmp_path / rain_name).write_bytes(b"reference rainfall\n")
    reference.update(
        canonical_input_sha256=canonical_input_hash(tmp_path / model_name),
        files_sha256={rain_name: assets.sha256(tmp_path / rain_name)},
    )
    monkeypatch.setattr(assets, "_asset_reference", lambda scenario: reference)

    archive = tmp_path / reference["source_archive"]
    with ZipFile(archive, "w") as bundle:
        bundle.writestr(f"SWMM/models/{model_name}", f'RG FILE "../rain/{rain_name}"\n')
        bundle.write(tmp_path / rain_name, f"SWMM/rain/{rain_name}")
        bundle.writestr("../unrelated.txt", "not a study input")
    return archive, reference


@pytest.mark.parametrize("local_archive", [False, True])
def test_paper_bellinge_prepares_inputs_and_reuses_verified_cache(monkeypatch, tmp_path, bellinge_archive, local_archive):
    from experiments.paper import assets

    archive, reference = bellinge_archive
    target = tmp_path / "inputs"
    requests = []

    def fetch(url, *, timeout):
        requests.append(url)
        return BytesIO(archive.read_bytes())

    monkeypatch.setattr(assets, "urlopen", fetch)
    args = ["assets", "bellinge", "--download-bellinge", str(target)]
    if local_archive:
        args.extend(("--archive", str(archive)))
    monkeypatch.setattr(sys, "argv", args)
    assets.main()
    assets.main()
    model_name = reference["input_filename"]
    rain_name, = reference["files_sha256"]
    assert {path.name for path in target.iterdir()} == {model_name, rain_name}
    assert (target / model_name).read_text() == f'RG FILE "{rain_name}"\n'
    assert not (tmp_path / "unrelated.txt").exists()
    assert requests == ([] if local_archive else [reference["archive_url"]])


def test_paper_bellinge_rejects_changed_rainfall_before_install(monkeypatch, tmp_path, bellinge_archive):
    from experiments.paper import assets

    archive, reference = bellinge_archive
    model_name = reference["input_filename"]
    rain_name, = reference["files_sha256"]
    with ZipFile(archive, "w") as bundle:
        bundle.write(tmp_path / model_name, model_name)
        bundle.writestr(rain_name, "modified rainfall")

    target = tmp_path / "inputs"
    with pytest.raises(ValueError, match="Missing or changed paper input"):
        assets.prepare_bellinge_assets(target, archive=archive)
    assert not list(target.iterdir())


def test_paper_comparison_rejects_mismatched_events(tmp_path):
    runs = {}
    for label, event in (("PPO", "one"), ("EFD", "two")):
        path = tmp_path / label
        (path / "aggregate").mkdir(parents=True)
        pd.DataFrame([{"event_id": event, "cso_volume": 1.0, "setting_changes": 0}]).to_csv(path / "aggregate/paper_event_metrics.csv", index=False)
        (path / "paper_provenance.json").write_text(json.dumps({"event_ids": [event]}))
        runs[label] = path
    with pytest.raises(ValueError, match="Event-set mismatch"):
        comparison_table(runs)


def test_paper_comparison_uses_cso_for_controllers_and_baselines(tmp_path):
    runs = {}
    for label, cso_volumes in (("PPO", [6.0, 9.0]), ("EFD", [8.0, 12.0])):
        path = tmp_path / label
        (path / "aggregate").mkdir(parents=True)
        pd.DataFrame({
            "event_id": ["first", "second"], "cso_volume": cso_volumes,
            "system_flood_volume": [100.0, 200.0], "setting_changes": [2, 3],
        }).to_csv(
            path / "aggregate/paper_event_metrics.csv", index=False,
        )
        (path / "paper_provenance.json").write_text(json.dumps({"event_ids": ["first", "second"]}))
        runs[label] = path
    events, summary = comparison_table(runs)
    assert events.to_dict("list") == {"event_id": ["first", "second"], "PPO": [6.0, 9.0], "EFD": [8.0, 12.0]}
    assert summary["cso_volume_m3"].tolist() == [15.0, 20.0]
    assert summary["difference_vs_EFD_pct"].tolist() == [-25.0, 0.0]


@pytest.mark.parametrize("manifest_ids, error", [
    (["storm_one"], None),
    (["other_storm"], "Missing or unexpected frozen events for EFD"),
    (None, r"EFD .*missing event_ids and run_manifest.json is absent"),
])
def test_paper_comparison_uses_manifest_when_provenance_lacks_event_ids(tmp_path, manifest_ids, error):
    (tmp_path / "aggregate").mkdir()
    pd.DataFrame([{"event_id": "storm_one", "cso_volume": 12.0, "setting_changes": 0}]).to_csv(
        tmp_path / "aggregate/paper_event_metrics.csv", index=False,
    )
    (tmp_path / "paper_provenance.json").write_text("{}")
    if manifest_ids is not None:
        (tmp_path / "run_manifest.json").write_text(json.dumps({"selected_event_ids": manifest_ids}))

    if error:
        with pytest.raises(ValueError, match=error):
            comparison_table({"EFD": tmp_path})
    else:
        _, summary = comparison_table({"EFD": tmp_path})
        assert summary["cso_volume_m3"].tolist() == [12.0]


def test_paper_comparison_report_reads_evaluated_checkpoints_and_baselines(monkeypatch, tmp_path):
    from experiments.paper import compare

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["compare"])
    for run_path, volume, mode in [
        ("Paper_test_astlingen_ppo", 123.45, "checkpoint"),
        ("Paper_test_astlingen_sac", 111.22, "checkpoint"),
        ("baselines/baseline_efd", 150, "efd"),
        ("baselines/baseline_fixed", 160, "fixed"),
        ("baselines/baseline_uncontrolled", 180, "uncontrolled"),
    ]:
        root = tmp_path / "runs" / run_path
        (root / "aggregate").mkdir(parents=True)
        pd.DataFrame([{"event_id": "storm_one", "cso_volume": volume, "setting_changes": 2}]).to_csv(
            root / "aggregate/paper_event_metrics.csv", index=False,
        )
        provenance = {"event_ids": ["storm_one"], "control_mode": mode, "split": "test"}
        if mode == "checkpoint":
            provenance["checkpoint"] = f"{run_path}/checkpoint_000042"
        (root / "paper_provenance.json").write_text(json.dumps(provenance))

    compare.main()
    output = tmp_path / "runs/comparison_test"
    html = (output / "index.html").read_text(encoding="utf-8")
    for text in ("123.45", "111.22", "storm_one", "Paper_test_astlingen_ppo/checkpoint_000042", "5 controllers"):
        assert text in html
    assert "CSO volume per event" in html and "<th>Event</th>" in html
    assert "<th>Actuator setting changes</th>" in html
    for filename in ("controller_comparison.svg", "controller_summary.csv", "event_comparison.svg", "event_comparison.csv"):
        assert filename in html and (output / filename).is_file()


@pytest.mark.parametrize("split, weight, error", [
    ("validation", 25, None),
    ("test", 25, "require validation results"),
    ("validation", None, "recorded weight"),
])
def test_paper_report_builds_action_penalty_plot_from_run_provenance(tmp_path, split, weight, error):
    from experiments.paper.compare import build_comparison_report

    runs = {}
    for alias, preset, action_weight, volumes, changes in [
        ("Primary", "astlingen_ppo", 0, [10, 20], [5, 7]),
        ("Variant", "astlingen_sac", weight, [8, 18], [2, 6]),
    ]:
        run = tmp_path / alias
        (run / "aggregate").mkdir(parents=True)
        events = ["event_one", "event_two"]
        pd.DataFrame({"event_id": events, "cso_volume": volumes, "setting_changes": changes}).to_csv(
            run / "aggregate/paper_event_metrics.csv", index=False,
        )
        (run / "paper_provenance.json").write_text(json.dumps({
            "event_ids": events, "split": split, "control_mode": "checkpoint", "checkpoint": str(run / "checkpoint"),
            "paper_preset": preset, "action_penalty": action_weight,
        }))
        runs[alias] = run
    output = tmp_path / "report"
    if error:
        with pytest.raises(ValueError, match=error):
            build_comparison_report(runs, output, action_penalty_plot=True)
        return
    html = build_comparison_report(runs, output, action_penalty_plot=True).read_text(encoding="utf-8")
    assert "action_penalty.svg" in html and (output / "action_penalty.svg").is_file()
    data = pd.read_csv(output / "action_penalty_summary.csv")
    assert data[["algorithm", "action_penalty_weight", "validation_cso_m3", "setting_changes"]].values.tolist() == [
        ["PPO", 0, 30, 12], ["SAC", 25, 26, 8],
    ]


@pytest.mark.parametrize("validation_baseline", ["matching", "missing", "test_split"])
def test_paper_report_compares_tested_checkpoint_on_both_splits(tmp_path, validation_baseline):
    from experiments.paper.compare import build_comparison_report

    frozen = configuration.load_split("astlingen_sac")["splits"]
    trial = tmp_path / "training"
    checkpoint = trial / "checkpoint_000001"
    (trial / "scenario").mkdir(parents=True)
    (trial / "scenario/eval_events.json").write_text(json.dumps({
        "events": [{"event_id": event_id} for event_id in frozen["validation"]],
    }))
    metric = "val/metric/cso_volume"
    (trial / "paper_checkpoint_selection.json").write_text(json.dumps({
        "checkpoint": str(checkpoint), "iteration": 2, "selection_split": "validation",
        "metric": metric, "value": 80, "test_results_used": False,
    }))
    (trial / "result.json").write_text("\n".join(
        json.dumps({"training_iteration": iteration, "env_runners/num_env_steps_sampled": steps, **validation})
        for iteration, steps, validation in [(1, 100, {}), (2, 130, {metric: 80}), (3, 140, {metric: 89})]
    ))
    test_sac = tmp_path / "test_sac"
    test_efd = tmp_path / "baseline_efd"
    entries = [
        (test_sac, "test", 8, {"control_mode": "checkpoint", "checkpoint": str(checkpoint)}),
        (test_efd, "test", 10, {"control_mode": "efd"}),
    ]
    if validation_baseline != "missing":
        split = "validation" if validation_baseline == "matching" else "test"
        entries.append((tmp_path / "baseline_efd_validation", split, 5, {"control_mode": "efd"}))
    for root, split, volume, record in entries:
        (root / "aggregate").mkdir(parents=True)
        events = frozen[split]
        pd.DataFrame({"event_id": events, "cso_volume": volume, "setting_changes": 2}).to_csv(
            root / "aggregate/paper_event_metrics.csv", index=False,
        )
        (root / "paper_provenance.json").write_text(json.dumps({"event_ids": events, "split": split, **record}))
    output = tmp_path / "report"
    html = build_comparison_report({"SAC": test_sac, "EFD": test_efd}, output).read_text(encoding="utf-8")
    assert html.index("Validation — checkpoint selection") < html.index("Held-out test")
    assert "20 events. Validation" in html and "19 events · 2 controllers" in html
    assert (output / "validation_trajectory.svg").is_file()
    history = pd.read_csv(output / "validation_trajectory.csv")
    assert history["sampled_control_steps"].tolist() == [230, 370]
    assert history["selected"].tolist() == [True, False]
    validation = pd.read_csv(output / "validation_summary.csv").set_index("controller")
    test = pd.read_csv(output / "controller_summary.csv").set_index("controller")
    assert validation.loc["SAC", "iteration"] == 2
    assert validation.loc["SAC", "cso_volume_m3"] == 80
    assert test.loc["SAC", "cso_volume_m3"] == 152
    assert test.loc["SAC", "difference_vs_EFD_pct"] == pytest.approx(-20)
    if validation_baseline == "matching":
        assert validation.loc["EFD", "cso_volume_m3"] == 100
        assert validation.loc["SAC", "difference_vs_EFD_pct"] == pytest.approx(-20)
    else:
        assert "EFD" not in validation.index
        assert "No EFD result on the validation split" in html


def test_validation_curve_does_not_infer_steps_from_incomplete_progress(tmp_path):
    from experiments.paper.compare import _validation_curve

    (tmp_path / "progress.csv").write_text(
        "training_iteration,env_runners/num_env_steps_sampled,val/metric/cso_volume\n"
        "1,100,53\n2,,\n3,150,47\n",
    )
    curve = _validation_curve(tmp_path, "val/metric/cso_volume")
    assert [row["sampled_control_steps"] for row in curve] == [100, None]
    assert [row["cso_volume_m3"] for row in curve] == [53, 47]


def test_bellinge_comparison_uses_selected_training_validation_without_replay(monkeypatch, tmp_path):
    from experiments.paper import compare
    from experiments.paper.select_checkpoint import SELECTION_FILENAME

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["compare", "--scenario", "bellinge"])
    trial = tmp_path / "runs/Paper_bellinge_ppo/bellinge_ppo_ab123_00000"
    eval_dir = trial / "artifacts/eval"
    eval_dir.mkdir(parents=True)
    (trial / "scenario").mkdir()
    checkpoint = str(trial / "checkpoint_000001")
    (trial / SELECTION_FILENAME).write_text(json.dumps({
        "checkpoint": checkpoint, "iteration": 10, "selection_split": "validation",
    }))
    (trial / "run_manifest.json").write_text(json.dumps({
        "experiment_id": "Paper_bellinge_ppo", "run_id": "bellinge_ppo",
        "env_config": {"control_interval_sec": 300},
        "metadata": {"paper_preset": "bellinge_ppo", "action_delta_penalty_weight": 0.0005},
    }))
    frozen = configuration.load_split("bellinge_ppo")
    events = [{"event_id": event_id, **frozen["events"][event_id]} for event_id in frozen["splits"]["validation"]]
    (trial / "scenario/eval_events.json").write_text(json.dumps({"events": events}))
    expected_volumes = []
    for event in events:
        options = event["input_overrides"]["options"]
        start = pd.to_datetime(options["START_DATE"] + " " + options["START_TIME"], format="%m/%d/%Y %H:%M:%S")
        end = pd.to_datetime(options["END_DATE"] + " " + options["END_TIME"], format="%m/%d/%Y %H:%M:%S")
        times = pd.date_range(start, end, freq="300s", inclusive="right").union([end])
        frame = pd.DataFrame({
            "swmm_time": times, "terminated": times == end, "truncated": False,
            "log_link.G71F68Yout1.flow": 0.25, "log_link.G71F68Yp1.flow": 0.0,
            "log_system.routing_stats.flooding": 0.0,
        })
        frame.to_csv(eval_dir / f"iter0010_w1_env0_{event['event_id']}.csv", index=False)
        expected_volumes.append(0.25 * (end - start).total_seconds())
    baseline = tmp_path / "runs/baselines/bellinge_native"
    (baseline / "aggregate").mkdir(parents=True)
    event_ids = frozen["splits"]["validation"]
    pd.DataFrame({"event_id": event_ids, "cso_volume": 5000, "setting_changes": 0}).to_csv(
        baseline / "aggregate/paper_event_metrics.csv", index=False,
    )
    (baseline / "paper_provenance.json").write_text(json.dumps({
        "event_ids": event_ids, "split": "validation", "control_mode": "native",
    }))

    compare.main()
    output = tmp_path / "runs/comparison_bellinge"
    table = pd.read_csv(output / "event_comparison.csv")
    assert table["event_id"].tolist() == event_ids
    assert table["PPO"].tolist() == expected_volumes
    assert checkpoint in (output / "index.html").read_text(encoding="utf-8")
    assert not (tmp_path / "runs/bellinge_validation").exists()


def test_paper_validation_selection_rejects_missing_events(tmp_path):
    from experiments.paper.select_checkpoint import verify_validation_artifacts

    (tmp_path / "scenario").mkdir()
    (tmp_path / "scenario/eval_events.json").write_text(json.dumps({"events": [{"event_id": "missing"}]}))
    (tmp_path / "run_manifest.json").write_text(json.dumps({"env_config": {"control_interval_sec": 300}}))
    with pytest.raises(ValueError, match="Incomplete validation"):
        verify_validation_artifacts(tmp_path, 5)


@pytest.mark.parametrize("preset, workers, mode, split, is_baseline, directory, event_count", [
    ("astlingen_ppo", 1, "single", "test", True, "runs/baselines", 19),
    ("astlingen_ppo", 5, "multiprocess", "validation", True, "runs/baselines", 20),
    ("astlingen_ppo", 5, "multiprocess", "test", False, "runs", 19),
    ("bellinge_ppo", 1, "single", "validation", False, "runs", 5),
])
def test_paper_execution_routes_runs(
    preset, workers, mode, split, is_baseline, directory, event_count, paper_scenario_builders, monkeypatch, tmp_path,
):
    from experiments.paper import execution

    class Inspected(Exception):
        pass

    class Inspector:
        def run(self, spec, context, *, run_id):
            assert spec.backend == "direct_executor"
            assert spec.backend_config["output_root"] == str(tmp_path / directory)
            assert spec.backend_config["mode"] == mode
            assert spec.backend_config["num_workers"] == workers
            assert spec.backend_config["show_progress"] is True
            assert bool(spec.env_config["control_specs"]) is not is_baseline
            assert len(spec.events) == event_count
            raise Inspected

    monkeypatch.setattr(execution, "RunOrchestrator", Inspector)
    with pytest.raises(Inspected):
        execution.execute(
            preset, input_path=tmp_path / "source.inp", workspace=tmp_path, split=split,
            run_id="layout_check", workers=workers, native_controls=is_baseline,
            policy="zero" if is_baseline else CheckpointPolicy(tmp_path / "checkpoint"),
        )
