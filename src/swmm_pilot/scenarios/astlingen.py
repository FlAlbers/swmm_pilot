"""Astlingen single-agent scenario configuration helpers.

Read this module top-to-bottom when authoring a nearby scenario:
1. file/catalog constants
2. default controls
3. observation surfaces
4. named task metrics
5. metric-based rewards
6. final `Scenario` assembly
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from swmm_pilot import control, reward, signal
from swmm_pilot.env.swmm_gym import ControlSpec
from swmm_pilot.orchestration import EventSpec
from swmm_pilot.reward_builder import WeightedStepPenaltySpec
from swmm_pilot.scenario_tools import compose_observation_spec
from swmm_pilot.scenario_tools.scenario import Scenario
from swmm_pilot.signal_builder import MetricSpec, SignalDefinition
from swmm_pilot.scenarios.astlingen_assets import ensure_astlingen_assets
from swmm_pilot.swmm_input import render_resolved_file_references


_DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]


# 1. Scenario source: which base SWMM model and rainfall catalog define Astlingen.
# Most nearby scenarios will replace these first.
ASTLINGEN_TUTORIAL_DIR_RELATIVE_PATH = Path("data/tutorial/astlingen")
ASTLINGEN_INPUT_RELATIVE_PATH = ASTLINGEN_TUTORIAL_DIR_RELATIVE_PATH / "Astlingen_SWMM.inp"
ASTLINGEN_RAIN_GAGE_IDS = ("RG1", "RG2", "RG3", "RG4")
ASTLINGEN_EVENT_CATALOG_RELATIVE_PATH = (
    ASTLINGEN_TUTORIAL_DIR_RELATIVE_PATH / "astlingen_event_catalog.json"
)

# 2. Default control surface: the four actuated Astlingen orifices and their
# discrete setting values. Training scripts can override this if they want a
# smaller action surface or continuous controls instead.
ASTLINGEN_CONTROL_SPECS = (
    control.orifice("V2").discrete(0.1075, 0.2366, 1.0),
    control.orifice("V3").discrete(0.3159, 0.6508, 1.0),
    control.orifice("V4").discrete(0.1894, 0.3523, 1.0),
    control.orifice("V6").discrete(0.1687, 0.4303, 1.0),
)
ASTLINGEN_DEFAULT_REWARD_SCALE = 1000.0
# 3. Astlingen-specific CSO convention.
# In this benchmark, CSO is not modeled as a separate outfall discharge signal.
# Instead, the benchmark uses flooding volume at these tagged nodes as a
# surrogate for CSO volume.
ASTLINGEN_CSO_NODE_WEIGHTS = {
    "T1": 1.0,
    "T2": 1.0,
    "T3": 1.0,
    "T4": 1.0,
    "T5": 1.0,
    "T6": 2.0,
    "CSO7": 2.0,
    "CSO8": 1.0,
    "CSO9": 2.0,
    "CSO10": 1.0,
}
ASTLINGEN_CSO_NODE_IDS = tuple(ASTLINGEN_CSO_NODE_WEIGHTS.keys())


def _default_repo_root() -> Path:
    return _DEFAULT_REPO_ROOT


def _default_astlingen_tutorial_dir() -> Path:
    return (_default_repo_root() / ASTLINGEN_TUTORIAL_DIR_RELATIVE_PATH).resolve()


def _build_action_settings(
    control_specs: Sequence[ControlSpec],
) -> dict[str, dict[str, Any]]:
    """Return report-friendly control metadata for each target."""
    settings: dict[str, dict[str, Any]] = {}
    for target in control_specs:
        settings[target.target_name] = {
            "asset_type": target.asset_type,
            "control_field": target.control_field,
            "action_mode": target.action_mode,
            "bounds": list(target.bounds) if target.bounds is not None else None,
            "discrete_values": list(target.discrete_values or ()),
            "label": target.resolved_label(),
        }
    return settings


# 4. Observation surfaces.
# These helpers answer: what should the controller see at each decision step?

def build_astlingen_observation_spec() -> list[str]:
    """Return the base observation surface for manual inspection and simple runs.

    This stays close to the historic Astlingen benchmark: a small set of node
    depths, actuator settings, and system rainfall summaries.
    """
    return [
        signal.node("T1").depth,
        signal.node("T2").depth,
        signal.node("T3").depth,
        signal.node("T4").depth,
        signal.node("T5").depth,
        signal.node("T6").depth,
        signal.node("J5").depth,
        signal.node("J6").depth,
        signal.node("J8").depth,
        signal.node("J9").depth,
        signal.node("J12").depth,
        signal.node("J13").depth,
        signal.node("J14").depth,
        signal.node("J17").depth,
        signal.link("V2").current_setting,
        signal.link("V3").current_setting,
        signal.link("V4").current_setting,
        signal.link("V6").current_setting,
        signal.system().rainfall,
        signal.system().rainfall_past(15),
        signal.system().rainfall_past(30),
        signal.system().rainfall_past(60),
    ]


def build_astlingen_rain_gage_observation_spec(
    gage_ids: Sequence[str] = ASTLINGEN_RAIN_GAGE_IDS,
) -> list[str]:
    """Return per-gage rainfall signals.

    Use this when you want the model to see rainfall split by gage instead of
    only the aggregated system rainfall.
    """
    refs: list[Any] = []
    for gage_id in gage_ids:
        refs.extend(
            [
                signal.raingage(gage_id).rainfall,
                signal.raingage(gage_id).rainfall_past(15),
                signal.raingage(gage_id).rainfall_past(30),
                signal.raingage(gage_id).rainfall_past(60),
            ]
        )
    return refs


def build_astlingen_training_observation_spec() -> list[str]:
    """Return the default training observation surface for Astlingen.

    Training uses per-gage rainfall plus cyclical time features, and drops the
    aggregated `system.rainfall*` signals to avoid redundant rainfall inputs.
    """
    return compose_observation_spec(
        build_astlingen_observation_spec(),
        exclude_prefixes=("system.rainfall",),
        include=(
            *build_astlingen_rain_gage_observation_spec(),
            signal.system().time_sin,
            signal.system().time_cos,
        ),
    )


# 5. Task metrics.
# These constants answer: which named physical outcomes should the scenario log
# and make available to rewards and reporting?

ASTLINGEN_CSO_VOLUME_METRIC = signal.compose(
    name="cso_volume",
    signals=(
        signal.node("T1").flooding_volume,
        signal.node("T2").flooding_volume,
        signal.node("T3").flooding_volume,
        signal.node("T4").flooding_volume,
        signal.node("T5").flooding_volume,
        signal.node("T6").flooding_volume,
        signal.node("CSO7").flooding_volume,
        signal.node("CSO8").flooding_volume,
        signal.node("CSO9").flooding_volume,
        signal.node("CSO10").flooding_volume,
    ),
    input_temporal="cumulative",
    time_transform="delta",
    aggregation="sum",
    negative_handling="clamp_zero",
    unit="m3",
    description="Astlingen surrogate CSO volume from flooding volume at CSO-tagged nodes.",
).track_as_metric()

ASTLINGEN_WWTP_VOLUME_METRIC = signal.compose(
    name="wwtp_volume",
    signals=(
        signal.node("Out_to_WWTP").total_inflow,
    ),
    input_temporal="rate",
    time_transform="integral",
    aggregation="sum",
    negative_handling="clamp_zero",
    unit="m3",
    description="Astlingen wastewater-treatment-plant inflow volume from the Out_to_WWTP outfall node.",
).track_as_metric()

ASTLINGEN_FLOOD_VOLUME_METRIC = signal.compose(
    name="flood_volume",
    signals=(
        signal.node("J1").flooding_volume,
        signal.node("J2").flooding_volume,
        signal.node("J3").flooding_volume,
        signal.node("J4").flooding_volume,
        signal.node("J5").flooding_volume,
        signal.node("J6").flooding_volume,
        signal.node("J7").flooding_volume,
        signal.node("J8").flooding_volume,
        signal.node("J9").flooding_volume,
        signal.node("J10").flooding_volume,
        signal.node("J11").flooding_volume,
        signal.node("J12").flooding_volume,
        signal.node("J13").flooding_volume,
        signal.node("J14").flooding_volume,
        signal.node("J15").flooding_volume,
        signal.node("J16").flooding_volume,
        signal.node("J17").flooding_volume,
        signal.node("J18").flooding_volume,
        signal.node("J19").flooding_volume,
        signal.node("Out_to_WWTP").flooding_volume,
    ),
    input_temporal="cumulative",
    time_transform="delta",
    aggregation="sum",
    negative_handling="clamp_zero",
    unit="m3",
    description="Astlingen flood volume outside the surrogate CSO node set.",
).track_as_metric()

ASTLINGEN_METRICS = (
    ASTLINGEN_CSO_VOLUME_METRIC,
    ASTLINGEN_WWTP_VOLUME_METRIC,
    ASTLINGEN_FLOOD_VOLUME_METRIC,
)


def build_astlingen_metrics() -> tuple[MetricSpec, ...]:
    """Return the named task metrics used by Astlingen experiments.

    These are always defined together:
    - `cso_volume`: surrogate CSO volume from flooding at CSO-tagged nodes
    - `wwtp_volume`: volume arriving at the WWTP outfall
    - `flood_volume`: flooding outside the surrogate CSO node set

    Rewards can then choose which of these metrics matter for one experiment.
    The scenario owns the metric definitions so every training script sees the
    same task vocabulary by default.
    """
    return ASTLINGEN_METRICS


# 6. Rewards.
# These helpers answer: given the fixed metric set above, which outcomes should
# be penalized for one experiment?

def build_astlingen_default_cso_reward(
    *,
    reward_scale: float = ASTLINGEN_DEFAULT_REWARD_SCALE,
    cso_weight: float = 1.0,
    action_delta_weight: float = 0.0,
) -> WeightedStepPenaltySpec:
    """Return the standard Astlingen reward.

    This keeps the classic Astlingen objective: penalize CSO volume, optionally
    with a small penalty on action changes.
    """
    return reward.weighted_step_penalty(
        weights={"cso_volume": float(cso_weight)},
        scale=float(reward_scale),
        action_delta_weight=float(action_delta_weight),
    )


def build_astlingen_floodpen_reward(
    *,
    reward_scale: float,
    cso_weight: float,
    flood_weight: float,
    action_delta_weight: float,
) -> WeightedStepPenaltySpec:
    """Return the flood-penalty Astlingen reward.

    This extends the standard reward by additionally penalizing flood volume.
    """
    return reward.weighted_step_penalty(
        weights={
            "cso_volume": float(cso_weight),
            "flood_volume": float(flood_weight),
        },
        scale=float(reward_scale),
        action_delta_weight=float(action_delta_weight),
    )


# 7. Extra logging surfaces.
# These are not part of the observation seen by the policy. They are additional
# signals that are useful for debugging, episode CSVs, and run summaries.

def build_astlingen_step_info_signal_refs() -> list[str]:
    """Return extra per-step logging signals beyond the observation spec."""
    return [
        signal.system().routing_stats("flooding"),
        signal.link("V2").flow,
        signal.link("V3").flow,
        signal.link("V4").flow,
        signal.link("V6").flow,
    ]


def build_astlingen_episode_summary_signal_refs() -> list[str]:
    """Return a compact default episode-summary signal set."""
    return [signal.system().routing_stats("flooding")]


def _validate_astlingen_input(*, shared_root: Path, base_input_file: Path) -> None:
    if not shared_root.exists():
        raise FileNotFoundError(
            f"Shared root does not exist: {shared_root}. "
            "Set SWMM_PILOT_SHARED_ROOT to a shared filesystem path."
        )
    if not base_input_file.exists():
        raise FileNotFoundError(f"Base SWMM input does not exist: {base_input_file}")


def ensure_astlingen_input_file(*, shared_root: Path) -> Path:
    """Ensure the default Astlingen source model exists under the repo data dir."""
    asset_root = _default_astlingen_tutorial_dir()
    assets = ensure_astlingen_assets(target_dir=asset_root)
    return assets.input_file.resolve()


def _find_section_start(lines: list[str], section_name: str) -> int | None:
    target = section_name.upper()
    for index, line in enumerate(lines):
        if line.strip().upper() == target:
            return index
    return None


def _find_section_end(lines: list[str], section_start: int) -> int:
    for index in range(section_start + 1, len(lines)):
        stripped = lines[index].strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            return index
    return len(lines)


def _replace_controls_section(lines: list[str], control_lines: Sequence[str]) -> list[str]:
    """Return one INP line list with the controls section replaced."""
    controls_start = _find_section_start(lines, "[CONTROLS]")
    if controls_start is None:
        rendered_lines = list(lines)
        rendered_lines.extend(["", "[CONTROLS]", *control_lines])
        return rendered_lines
    controls_end = _find_section_end(lines, controls_start)
    return list(lines[: controls_start + 1]) + list(control_lines) + list(lines[controls_end:])


def _render_astlingen_agent_input(source_input_file: Path) -> str:
    """Return a runtime Astlingen input where embedded SWMM controls are removed."""
    source_text = source_input_file.read_text(encoding="utf-8")
    source_text = render_resolved_file_references(source_text, source_input_file.parent)
    lines = source_text.splitlines()
    rendered_lines = _replace_controls_section(
        lines,
        [";; stripped by swmm_pilot so agent controls own the Astlingen actuators"],
    )
    return "\n".join(rendered_lines) + ("\n" if source_text.endswith("\n") else "")


def _render_astlingen_controlled_input(
    source_input_file: Path,
    *,
    control_rules_text: str,
) -> str:
    """Return one runtime Astlingen input with an explicit SWMM controls block."""
    source_text = source_input_file.read_text(encoding="utf-8")
    source_text = render_resolved_file_references(source_text, source_input_file.parent)
    lines = source_text.splitlines()
    rendered_lines = _replace_controls_section(
        lines,
        [line.rstrip() for line in control_rules_text.splitlines()],
    )
    return "\n".join(rendered_lines) + ("\n" if source_text.endswith("\n") else "")


def resolve_astlingen_runtime_input(
    *,
    shared_root: Path,
    base_input_file: Path | None = None,
    strip_model_controls: bool = True,
) -> Path:
    """Return the SWMM input path used by Astlingen RL runtime."""
    shared_root = Path(shared_root).resolve()
    source_input = (
        Path(base_input_file).resolve()
        if base_input_file is not None
        else ensure_astlingen_input_file(shared_root=shared_root)
    )
    if not strip_model_controls:
        return source_input

    generated_dir = (shared_root / "runs" / "_generated_inputs" / "Astlingen").resolve()
    generated_dir.mkdir(parents=True, exist_ok=True)
    target_input = generated_dir / f"{source_input.stem}_agent_control.inp"
    rendered_text = _render_astlingen_agent_input(source_input)
    if not target_input.exists() or target_input.read_text(encoding="utf-8") != rendered_text:
        target_input.write_text(rendered_text, encoding="utf-8")
    return target_input


def resolve_astlingen_runtime_input_with_controls(
    *,
    shared_root: Path,
    control_rules_file: Path,
    base_input_file: Path | None = None,
    variant_name: str = "custom_control",
) -> Path:
    """Return one generated Astlingen input with an explicit replacement control block."""
    shared_root = Path(shared_root).resolve()
    source_input = (
        Path(base_input_file).resolve()
        if base_input_file is not None
        else ensure_astlingen_input_file(shared_root=shared_root)
    )
    control_rules_text = Path(control_rules_file).resolve().read_text(encoding="utf-8")
    generated_dir = (shared_root / "runs" / "_generated_inputs" / "Astlingen").resolve()
    generated_dir.mkdir(parents=True, exist_ok=True)
    target_input = generated_dir / f"{source_input.stem}_{variant_name}.inp"
    rendered_text = _render_astlingen_controlled_input(
        source_input,
        control_rules_text=control_rules_text,
    )
    if not target_input.exists() or target_input.read_text(encoding="utf-8") != rendered_text:
        target_input.write_text(rendered_text, encoding="utf-8")
    return target_input


# 8. Final scenario assembly.
# This is the main public entrypoint: it combines the model path, events,
# observations, metrics, reward, and a few runtime options into one `Scenario`.

def build_astlingen_scenario(
    *,
    shared_root: Path,
    train_events: Sequence[EventSpec],
    eval_events: Sequence[EventSpec] = (),
    base_input_file: Path | None = None,
    observation_spec: Sequence[Any] | None = None,
    control_specs: Sequence[ControlSpec] | None = None,
    metrics: Sequence[SignalDefinition] | None = None,
    metric_reward: WeightedStepPenaltySpec | None = None,
    control_interval_sec: int = 60,
    step_info_signal_refs: Sequence[Any] | None = None,
    episode_summary_signal_refs: Sequence[Any] | None = None,
    reward_scale: float = ASTLINGEN_DEFAULT_REWARD_SCALE,
    strip_model_controls: bool = True,
    metadata: Mapping[str, Any] | None = None,
    env_options: Mapping[str, Any] | None = None,
) -> Scenario:
    """Build the public `Scenario` used by training and execution code.

    Most users should override only:
    - `train_events` / `eval_events`
    - `control_interval_sec`
    - `control_specs` if switching discrete/continuous control
    - `observation_spec` if changing what the agent sees
    - `metric_reward` if changing the optimization objective

    Everything else defaults to the standard Astlingen single-agent setup.
    """
    shared_root = Path(shared_root).resolve()
    source_input = (
        Path(base_input_file).resolve()
        if base_input_file is not None
        else ensure_astlingen_input_file(shared_root=shared_root)
    )
    resolved_input = resolve_astlingen_runtime_input(
        shared_root=shared_root,
        base_input_file=source_input,
        strip_model_controls=strip_model_controls,
    )
    _validate_astlingen_input(shared_root=shared_root, base_input_file=resolved_input)
    resolved_control_specs = list(
        control_specs
        if control_specs is not None
        else ASTLINGEN_CONTROL_SPECS
    )
    # Named composed signals are part of the scenario definition. Rewards only
    # decide how to weight them; they do not create or derive them themselves.
    resolved_metrics = tuple(metrics or ASTLINGEN_METRICS)
    resolved_metric_reward = metric_reward
    if resolved_metric_reward is None:
        # If the caller does not provide a custom reward, fall back to the
        # classic Astlingen objective: penalize only CSO volume.
        if not any(metric_spec.name == "cso_volume" for metric_spec in resolved_metrics):
            raise ValueError(
                "Astlingen default metric_reward requires a 'cso_volume' composed signal. "
                "Pass metric_reward explicitly when overriding metrics."
            )
        resolved_metric_reward = build_astlingen_default_cso_reward(
            reward_scale=reward_scale
        )
    # This metadata is written into run manifests and reports so the experiment
    # can be understood later without re-reading the script.
    scenario_metadata = {
        "shared_root": str(shared_root),
        "base_input_file": str(resolved_input),
        "source_input_file": str(source_input),
        "action_settings": _build_action_settings(resolved_control_specs),
        "reward_scale": float(reward_scale),
        "strip_model_controls": bool(strip_model_controls),
        "cso_node_ids": ASTLINGEN_CSO_NODE_IDS,
        "train_event_ids": tuple(event.event_id for event in train_events),
        "eval_event_ids": tuple(event.event_id for event in eval_events),
        "train_event_count": len(train_events),
        "eval_event_count": len(eval_events),
    }
    if metadata:
        scenario_metadata.update(dict(metadata))
    # These env options are genuinely runtime-facing and should stay small.
    scenario_env_options = {
        "cso_node_ids": ASTLINGEN_CSO_NODE_IDS,
    }
    if env_options:
        scenario_env_options.update(dict(env_options))
    return Scenario(
        inp_path=resolved_input,
        observation_spec=list(observation_spec or build_astlingen_training_observation_spec()),
        control_specs=resolved_control_specs,
        metrics=resolved_metrics,
        reward_fn=None,
        metric_reward=resolved_metric_reward,
        train_events=tuple(train_events),
        eval_events=tuple(eval_events),
        control_interval_sec=int(control_interval_sec),
        step_info_signals=list(step_info_signal_refs or build_astlingen_step_info_signal_refs()),
        episode_summary_signals=list(
            episode_summary_signal_refs or build_astlingen_episode_summary_signal_refs()
        ),
        metadata=scenario_metadata,
        env_options=scenario_env_options,
    )


__all__ = [
    "ASTLINGEN_CSO_NODE_WEIGHTS",
    "ASTLINGEN_CONTROL_SPECS",
    "ASTLINGEN_CSO_NODE_IDS",
    "ASTLINGEN_DEFAULT_REWARD_SCALE",
    "ASTLINGEN_EVENT_CATALOG_RELATIVE_PATH",
    "ASTLINGEN_INPUT_RELATIVE_PATH",
    "ASTLINGEN_RAIN_GAGE_IDS",
    "ASTLINGEN_TUTORIAL_DIR_RELATIVE_PATH",
    "build_astlingen_default_cso_reward",
    "build_astlingen_episode_summary_signal_refs",
    "build_astlingen_floodpen_reward",
    "build_astlingen_metrics",
    "build_astlingen_observation_spec",
    "build_astlingen_rain_gage_observation_spec",
    "build_astlingen_scenario",
    "build_astlingen_step_info_signal_refs",
    "build_astlingen_training_observation_spec",
    "ensure_astlingen_input_file",
    "resolve_astlingen_runtime_input",
    "resolve_astlingen_runtime_input_with_controls",
]
