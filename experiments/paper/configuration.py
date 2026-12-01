"""Build public Scenario/TrainingSpec objects from the recorded paper settings."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from swmm_pilot import signal
from swmm_pilot.env.control_contract import ControlSpec
from swmm_pilot.orchestration import EventSpec
from swmm_pilot.scenario_tools import Scenario
from swmm_pilot.scenarios.astlingen import (
    build_astlingen_default_cso_reward,
    build_astlingen_scenario,
)
from swmm_pilot.scenarios.bellinge import (
    build_bellinge_floodpen_reward,
    build_bellinge_scenario,
)
from swmm_pilot.training import (
    CheckpointConfig,
    DistributedTopology,
    EpisodeArtifactConfig,
    EvaluationConfig,
    MetricTrackingConfig,
    PpoConfig,
    RllibBackendConfig,
    RunConfig,
    SacConfig,
    SamplingConfig,
    TrackingConfig,
    TrainingSpec,
)


PAPER_ROOT = Path(__file__).resolve().parent
PRESET_NAMES = ("astlingen_ppo", "astlingen_sac", "bellinge_ppo")


def training_experiment_id(name: str) -> str:
    return f"Paper_{name}"


def load_preset(name: str) -> dict[str, Any]:
    """Return one checked-in study definition rather than mutable script defaults."""
    if name not in PRESET_NAMES:
        raise ValueError(f"Unknown paper preset: {name}")
    return json.loads((PAPER_ROOT / "reference" / "presets.json").read_text(encoding="utf-8"))[name]


def load_split(name: str) -> dict[str, Any]:
    """Load the original event identities, ordering, and simulation windows."""
    scenario = load_preset(name)["scenario"]
    return json.loads((PAPER_ROOT / "reference" / f"{scenario}_events.json").read_text(encoding="utf-8"))


def event_specs(name: str, split: str, input_path: Path) -> tuple[EventSpec, ...]:
    """Replay exact saved windows; do not resample events from a seed."""
    frozen = load_split(name)
    event_ids = frozen["splits"].get(split, [])
    if not event_ids:
        raise ValueError(f"No {split} events are defined for {name}.")
    return tuple(
        EventSpec(
            event_id=event_id,
            base_input_file=input_path,
            overrides=frozen["events"][event_id]["input_overrides"],
        )
        for event_id in event_ids
    )


def observation_spec(name: str) -> list[Any]:
    """Preserve the recorded feature order and physical scaling exactly."""
    refs = []
    for row in load_preset(name)["observation_spec_rows"]:
        if not row["transform"]:
            refs.append(row["source"])
            continue
        if row["transform"] != "affine":
            raise ValueError(f"Unsupported recorded transform: {row['transform']}")
        refs.append(signal.NormalizedSignalSpec(
            source=row["source"],
            scale=float(row["scale"]),
            center=float(row["center"]),
            clip=tuple(json.loads(row["clip"])) if row["clip"] else None,
            label=row["feature_label"],
        ))
    return refs


def build_scenario(
    name: str,
    *,
    input_path: Path,
    workspace: Path,
    action_penalty: float | None = None,
) -> Scenario:
    """Use framework scenario builders without importing development scripts."""
    preset = load_preset(name)
    reward = preset["reward"]
    weight = reward["action_delta_weight"] if action_penalty is None else action_penalty
    if weight < 0:
        raise ValueError("Action penalty must be nonnegative.")
    arguments = dict(
        shared_root=workspace,
        base_input_file=input_path,
        train_events=event_specs(name, "train", input_path),
        eval_events=event_specs(name, "validation", input_path),
        observation_spec=observation_spec(name),
        control_specs=tuple(
            ControlSpec(**{
                **row,
                "discrete_values": tuple(row["discrete_values"]) if row["discrete_values"] is not None else None,
                "bounds": tuple(row["bounds"]) if row["bounds"] is not None else None,
            })
            for row in preset["control_specs"]
        ),
        metrics=tuple(
            signal.compose(
                signals=row["signal"]["sources"],
                **{key: value for key, value in row["signal"].items() if key != "sources"},
            ).track_as_metric(**row["exposure"])
            for row in preset["metric_specs"]
        ),
        control_interval_sec=preset["control_interval_sec"],
        reward_scale=reward["scale"],
        strip_model_controls=True,
        metadata={
            "paper_preset": name,
            "event_split_seed": load_split(name)["selection_seed"],
            "action_delta_penalty_weight": weight,
        },
        env_options=dict(preset["env_options"]),
    )
    if preset["scenario"] == "astlingen":
        scenario = build_astlingen_scenario(
            **arguments,
            metric_reward=build_astlingen_default_cso_reward(
                reward_scale=reward["scale"], action_delta_weight=weight,
            ),
        )
    else:
        scenario = build_bellinge_scenario(
            **arguments,
            metric_reward=build_bellinge_floodpen_reward(
                reward_scale=reward["scale"],
                cso_weight=reward["cso_weight"],
                flood_weight=reward["flood_weight"],
                action_delta_weight=weight,
            ),
        )
    return replace(
        scenario,
        train_events=event_specs(name, "train", scenario.base_input_file),
        eval_events=event_specs(name, "validation", scenario.base_input_file),
    )


def build_training_spec(
    name: str,
    *,
    input_path: Path,
    workspace: Path,
    run_id: str,
    tracking_uri: str | None = None,
    action_penalty: float | None = None,
) -> TrainingSpec:
    """Build the final study settings through the public training surface."""
    preset = load_preset(name)
    scenario = build_scenario(name, input_path=input_path, workspace=workspace, action_penalty=action_penalty)
    if name == "bellinge_ppo":
        scenario = replace(scenario, env_options={
            **scenario.env_options,
            "log_spec": list(dict.fromkeys(source for metric in scenario.metrics for source in metric.sources)),
        })
    algorithm_type = SacConfig if name == "astlingen_sac" else PpoConfig
    experiment_id = training_experiment_id(name)
    return TrainingSpec(
        scenario=scenario,
        run=RunConfig(experiment_id, run_id, workspace / "runs"),
        algorithm=algorithm_type(**preset["algorithm"]),
        topology=DistributedTopology.remote_only(10),
        evaluation=EvaluationConfig(
            interval=preset["evaluation_interval"],
            duration=len(scenario.eval_events),
            num_env_runners=5,
            sample_timeout_s=1800.0,
            force_final_evaluation=preset["force_final_evaluation"],
        ),
        sampling=SamplingConfig(
            preserve_episodes=False,
            fragment_length=preset["fragment_length"],
            sample_timeout_s=preset["sample_timeout_s"],
        ),
        checkpointing=CheckpointConfig(frequency=5, num_to_keep=None, at_end=True),
        episode_artifacts=EpisodeArtifactConfig(
            train_episode_artifact_mode=preset["train_episode_artifact_mode"], eval_episode_artifact_mode="full",
        ),
        metric_tracking=MetricTrackingConfig(event_metric_info_keys=tuple(metric.name for metric in scenario.metrics)),
        tracking=TrackingConfig(tracking_uri=tracking_uri, tracking_experiment=experiment_id if tracking_uri else None),
        rllib=RllibBackendConfig(algo_config=preset["rllib_overrides"]),
        training_iterations=1000,
        max_env_steps=preset["max_env_steps"],
        seed=preset["seed"],
        metadata={"paper_preset": name},
    )
