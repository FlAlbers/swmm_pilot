"""Shared helpers for manual SWMM smoke, contract, and workflow scripts."""

from __future__ import annotations

from collections.abc import Sequence
import copy
import os
from pathlib import Path
from typing import Any

from swmm_pilot.scenarios.astlingen import resolve_astlingen_runtime_input


def build_default_obs_labels(
    *,
    obs_node_ids: Sequence[str],
    actuator_ids: Sequence[str],
    obs_link_ids: Sequence[str] | None = None,
    depth_units: str | None = None,
    flow_units: str | None = None,
) -> list[str]:
    """Build labels for the default dict observation layout used by SwmmGym."""
    link_ids = list(obs_link_ids or [])
    depth_suffix = f" ({depth_units})" if depth_units else ""
    flow_suffix = f" ({flow_units})" if flow_units else ""
    return (
        [f"node_depth:{node_id}{depth_suffix}" for node_id in obs_node_ids]
        + [f"node_flood_delta:{node_id}" for node_id in obs_node_ids]
        + [f"link_flow:{link_id}{flow_suffix}" for link_id in link_ids]
        + [f"act_setting:{link_id}" for link_id in actuator_ids]
        + ["precip_mmph", "precip_sum_0min_mm", "precip_sum_15min_mm", "precip_sum_60min_mm"]
        + ["time_sin", "time_cos"]
        + ["total_flood_delta"]
    )


def flatten_default_obs(obs_dict: dict[str, Any]) -> list[float]:
    """Flatten the default dict observation emitted by SwmmGym."""
    values: list[float] = []
    values.extend(obs_dict["node_depth"])
    values.extend(obs_dict["node_flood_delta"])
    if "link_flow" in obs_dict:
        values.extend(obs_dict["link_flow"])
    values.extend(obs_dict["act_setting"])
    values.extend(obs_dict["precip_mmph"])
    values.extend(obs_dict["precip_sum_mm"])
    values.extend(obs_dict["time"])
    values.extend(obs_dict["totals"])
    return values


def print_result(name: str, **metrics: Any) -> None:
    """Emit a compact, greppable result line."""
    detail = " ".join(f"{key}={value}" for key, value in metrics.items())
    if detail:
        print(f"RESULT: PASS name={name} {detail}")
        return
    print(f"RESULT: PASS name={name}")


def resolve_smoke_astlingen_input(*, shared_root: str | Path | None = None) -> Path:
    """Return one Astlingen input path for smoke tests, downloading assets if needed."""
    if shared_root is None:
        repo_root = Path(__file__).resolve().parents[2]
        resolved_shared_root = Path(
            os.environ.get("SWMM_PILOT_SHARED_ROOT", str(repo_root))
        ).resolve()
    else:
        resolved_shared_root = Path(shared_root).resolve()
    return resolve_astlingen_runtime_input(shared_root=resolved_shared_root)


def build_standalone_algo_with_storage(
    algo_config,
    *,
    output_root: str | Path,
    experiment_id: str,
    run_id: str,
):
    """Build one standalone RLlib algo with explicit writable Tune storage."""
    from ray.train._internal.storage import StorageContext
    from ray.tune.registry import get_trainable_cls

    algo_class = getattr(algo_config, "algo_class", None)
    if isinstance(algo_class, str):
        algo_class = get_trainable_cls(algo_class)
    if algo_class is None:
        raise ValueError("AlgorithmConfig is missing algo_class for standalone smoke build.")

    storage = StorageContext(
        storage_path=str(output_root),
        experiment_dir_name=str(experiment_id),
        trial_dir_name=str(run_id),
    )
    return algo_class(
        config=copy.deepcopy(algo_config),
        storage=storage,
    )
