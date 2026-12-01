"""Execute paper baselines and deterministic checkpoint policies via orchestration."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from swmm_pilot.orchestration import RunOrchestrator, RunSpec, SchedulerContext

from .configuration import build_scenario, event_specs, load_preset, load_split
from .episode_window import completed_step_durations
from .train import runtime_provenance


@dataclass
class CheckpointPolicy:
    """Load one trusted RLModule per process and use native deterministic inference."""

    checkpoint: Path
    _module: Any = field(init=False, default=None, repr=False)

    def __call__(self, env: Any, observation: Any, info: dict, step: int) -> Any:
        import torch
        from ray.rllib.core.columns import Columns
        from ray.rllib.core.rl_module.rl_module import RLModule

        if self._module is None:
            module_path = self.checkpoint / "learner_group/learner/rl_module/default_policy"
            if not module_path.is_dir():
                raise FileNotFoundError(f"RLModule not found in checkpoint: {module_path}")
            self._module = RLModule.from_checkpoint(str(module_path))
            self._module.eval()
        with torch.inference_mode():
            batch = {Columns.OBS: torch.as_tensor(np.asarray(observation), dtype=torch.float32).unsqueeze(0)}
            output = self._module.forward_inference(batch)
            distribution = self._module.get_inference_action_dist_cls().from_logits(output[Columns.ACTION_DIST_INPUTS])
            action = distribution.to_deterministic().sample().cpu().numpy()[0]
        if not env.action_space.contains(action):
            raise ValueError(f"Checkpoint action does not match the scenario action space: {action}")
        return action


def summarize_steps(frame: pd.DataFrame, event: dict, metrics: list[dict], *, control_interval_sec: int = 300) -> dict[str, float]:
    """Recompute the recorded metric integrals from explicit raw signal logs."""
    durations = completed_step_durations(frame, event, control_interval_sec)
    totals = {}
    for metric in metrics:
        definition = metric["signal"]
        if definition["aggregation"] != "sum" or definition["negative_handling"] != "clamp_zero":
            raise ValueError(f"Unsupported paper metric definition: {definition}")
        components = []
        for source in definition["sources"]:
            values = pd.to_numeric(frame[f"log_{source}"], errors="raise")
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite signal values: {source}")
            if definition["time_transform"] == "integral":
                values = values * durations
            elif definition["time_transform"] == "delta":
                values = values - values.shift(fill_value=0.0)
            else:
                raise ValueError(f"Unsupported time transform: {definition['time_transform']}")
            components.append(values.clip(lower=0))
        total = sum(components).sum()
        if not np.isfinite(total):
            raise ValueError(f"Nonfinite metric: {definition['name']}")
        totals[definition["name"]] = float(total)
    action_columns = [name for name in frame if name.startswith("decoded_action_")]
    totals["setting_changes"] = int((frame[action_columns].diff().abs() > 1e-9).sum().sum()) if action_columns else 0
    return totals


def execute(
    name: str,
    *,
    input_path: Path,
    workspace: Path,
    split: str,
    run_id: str,
    workers: int,
    policy: str | CheckpointPolicy,
    native_controls: bool = False,
    selected_on_validation: bool = False,
    action_penalty: float | None = None,
    control_mode: str | None = None,
) -> Path:
    """Keep local execution on the existing RunOrchestrator/adapter path."""
    if workers < 1:
        raise ValueError("At least one worker is required.")
    scenario = build_scenario(name, input_path=input_path, workspace=workspace, action_penalty=action_penalty)
    base_input = input_path if native_controls else scenario.base_input_file
    events = event_specs(name, split, base_input)
    env_config = scenario.build_env_config()
    env_config["inp_path"] = str(base_input)
    env_config["episode_artifact_mode"] = "full"
    env_config["log_spec"] = list(dict.fromkeys(source for metric in scenario.metrics for source in metric.sources))
    output_root = workspace / "runs"
    if isinstance(policy, str):
        env_config["control_specs"] = []
        env_config.pop("action_encoding", None)
        output_root = output_root / "baselines"
    if (output_root / run_id).exists():
        raise FileExistsError(f"Evaluation output already exists: {output_root / run_id}")
    spec = RunSpec(
        experiment_id=f"Paper_{name}_{split}",
        events=events,
        env_config=env_config,
        backend="direct_executor",
        backend_config={
            "output_root": str(output_root), "policy": policy, "num_workers": workers,
            "mode": "multiprocess" if workers > 1 else "single",
            "write_episode_logs": True, "write_env_artifacts": True,
            "show_progress": True,
        },
        metadata={"paper_preset": name, "split": split, "selected_on_validation": selected_on_validation, "control_mode": control_mode or "checkpoint"},
    )
    result = RunOrchestrator().run(spec, SchedulerContext.local_default(), run_id=run_id)
    if result.execution_result.status != "FINISHED":
        raise RuntimeError(f"Evaluation failed: {result.execution_result}")
    print(f"{run_id}: checking completed events and summarizing results", flush=True)
    run_root = output_root / result.run_id
    provenance = runtime_provenance(name, input_path)
    provenance.update(split=split, event_ids=[event.event_id for event in events], selected_on_validation=selected_on_validation, action_penalty=scenario.metric_reward.action_delta_weight, control_mode=control_mode or "checkpoint")
    if isinstance(policy, CheckpointPolicy):
        provenance["checkpoint"] = str(policy.checkpoint)
    return summarize_run(run_root, name, provenance)


def summarize_run(run_root: Path, name: str, provenance: dict) -> Path:
    """Check the saved logs and write the paper comparison inputs."""
    preset = load_preset(name)
    frozen = load_split(name)
    expected_ids = set(frozen["splits"][provenance["split"]])
    if not expected_ids or expected_ids != set(provenance["event_ids"]):
        raise ValueError("Run manifest does not match the frozen event split.")
    table = pd.read_csv(run_root / "aggregate/event_metrics.csv")
    if set(table["event_id"]) != expected_ids or table["event_id"].duplicated().any() or not table["status"].eq("completed").all():
        raise ValueError("Evaluation does not contain exactly one completed result per expected event.")
    rows = []
    for record in table.to_dict("records"):
        event_id = record["event_id"]
        frame = pd.read_csv(record["env_csv_path"])
        try:
            metrics = summarize_steps(
                frame, frozen["events"][event_id], preset["metric_specs"],
                control_interval_sec=preset["control_interval_sec"],
            )
        except ValueError as exc:
            raise ValueError(f"{event_id}: {exc}") from exc
        last = frame.iloc[-1]
        if preset["scenario"] == "astlingen":
            system_flood = float(last["total_flood_vol"])
            if not math.isfinite(system_flood) or system_flood < 0:
                raise ValueError(f"Invalid system flooding volume for {record['event_id']}")
            metrics["system_flood_volume"] = system_flood
        rows.append({"event_id": record["event_id"], **metrics})
    pd.DataFrame(rows).to_csv(run_root / "aggregate/paper_event_metrics.csv", index=False)
    (run_root / "paper_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    return run_root
