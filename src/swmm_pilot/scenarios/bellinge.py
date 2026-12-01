"""Bellinge single-agent scenario configuration helpers.

This module follows the same authoring order as the Astlingen scenario:
1. source files and default controls
2. observation surface
3. named task metrics
4. metric-driven rewards
5. extra logging surfaces
6. final `Scenario` assembly

The first public Bellinge control task focuses on the local storage-pipe and
basin subsystem described in Pedersen et al. (2021):
- overflow structures `G71F05R`, `G71F04R`, and `G71F06R`
- storage basin / pump sump `G71F68Y`
- return pump `G71F68Yp1`
- flushing gate `G71F05R_skylo1`

The tracked SWMM input already contains local rule-based `[CONTROLS]` for these
assets. For RL training we strip those embedded rules into a generated runtime
input so the agent owns the actuator decisions directly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from swmm_pilot import control, reward, signal
from swmm_pilot.env.swmm_gym import ControlSpec
from swmm_pilot.orchestration import EventSpec
from swmm_pilot.reward_builder import WeightedStepPenaltySpec
from swmm_pilot.scenario_tools.scenario import Scenario
from swmm_pilot.signal_builder import MetricSpec, SignalDefinition
from swmm_pilot.swmm_input import render_resolved_file_references


# 1. Scenario source and default control surface.
# This points to the tracked Bellinge SWMM model. Training runs materialize a
# derived runtime input with `[CONTROLS]` stripped so the agent fully owns the
# local pump/gate decisions.
BELLINGE_INPUT_RELATIVE_PATH = Path("data/Bellinge/BellingeSWMM_v021_nopervious.inp")
BELLINGE_EVENT_CATALOG_RELATIVE_PATH = Path("data/Bellinge/bellinge_event_catalog.json")
BELLINGE_RAIN_GAGE_IDS = ("rg5425", "rg5427")
BELLINGE_DEFAULT_REWARD_SCALE = 1000.0

# The first benchmark keeps the control surface simple and close to the local
# rule logic already described in the paper:
# - the basin return pump is off/on
# - the flushing gate is closed/open
#
# We encode both as two-point discrete controls instead of `binary` so PPO sees
# a `MultiDiscrete([2, 2])` action space, which RLlib supports more reliably
# than `MultiBinary`.
BELLINGE_CONTROL_SPECS = (
    control.pump("G71F68Yp1").discrete(0.0, 1.0),
    control.orifice("G71F05R_skylo1").discrete(0.0, 1.0),
)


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


def _render_bellinge_agent_input(source_input_file: Path) -> str:
    """Return a runtime input where embedded local SWMM controls are removed."""
    source_text = source_input_file.read_text(encoding="utf-8")
    source_text = render_resolved_file_references(source_text, source_input_file.parent)
    lines = source_text.splitlines()
    controls_start = _find_section_start(lines, "[CONTROLS]")
    if controls_start is None:
        rendered_lines = lines
    else:
        controls_end = _find_section_end(lines, controls_start)
        rendered_lines = (
            lines[: controls_start + 1]
            + [
                ";; stripped by swmm_pilot so agent controls own the local RTC assets",
            ]
            + lines[controls_end:]
        )
    return "\n".join(rendered_lines) + ("\n" if source_text.endswith("\n") else "")


def resolve_bellinge_runtime_input(
    *,
    shared_root: Path,
    base_input_file: Path | None = None,
    strip_model_controls: bool = True,
) -> Path:
    """Return the SWMM input path used by Bellinge training/runtime.

    When `strip_model_controls=True`, this writes a generated runtime input under
    `runs/_generated_inputs/Bellinge/` so the tracked source model stays
    untouched.
    """
    shared_root = Path(shared_root).resolve()
    source_input = (
        Path(base_input_file).resolve()
        if base_input_file is not None
        else (shared_root / BELLINGE_INPUT_RELATIVE_PATH).resolve()
    )
    if not strip_model_controls:
        return source_input

    generated_dir = (shared_root / "runs" / "_generated_inputs" / "Bellinge").resolve()
    generated_dir.mkdir(parents=True, exist_ok=True)
    target_input = generated_dir / f"{source_input.stem}_agent_control.inp"
    rendered_text = _render_bellinge_agent_input(source_input)
    if not target_input.exists() or target_input.read_text(encoding="utf-8") != rendered_text:
        target_input.write_text(rendered_text, encoding="utf-8")
    return target_input


# 2. Observation surface.
# This is intentionally local and explicit:
# - upstream and downstream hydraulic states around the storage subsystem
# - actuator states
# - direct pump/overflow flow signals
# - rainfall from the two permanent gauges
# - cyclical time features

def build_bellinge_observation_spec() -> list[str]:
    """Return the default training observation surface for the Bellinge task."""
    return [
        signal.node("G71F05R").depth,
        signal.node("G71F04R").depth,
        signal.node("G71F06R").depth,
        signal.node("G71F68Y").depth,
        signal.node("G71F05R_skyl").depth,
        signal.link("G71F68Yp1").pump_current_setting,
        signal.link("G71F05R_skylo1").current_setting,
        signal.link("G71F68Yp1").flow,
        signal.link("G71F68Yout1").flow,
        signal.raingage("rg5425").rainfall,
        signal.raingage("rg5425").rainfall_past(15),
        signal.raingage("rg5425").rainfall_past(60),
        signal.raingage("rg5427").rainfall,
        signal.raingage("rg5427").rainfall_past(15),
        signal.raingage("rg5427").rainfall_past(60),
        signal.system().time_sin,
        signal.system().time_cos,
    ]


# 3. Task metrics.
# These constants define the scenario vocabulary. Rewards decide which of them
# matter.

BELLINGE_CSO_VOLUME_METRIC = signal.volume_from_rate(
    "cso_volume",
    (
        signal.link("G71F68Yout1").flow,
    ),
    positive_only=True,
    description="Combined sewer overflow volume discharged from the G71F68Y basin outlet.",
).track_as_metric()

BELLINGE_PUMPBACK_VOLUME_METRIC = signal.volume_from_rate(
    "pumpback_volume",
    (
        signal.link("G71F68Yp1").flow,
    ),
    positive_only=True,
    description="Volume pumped back from G71F68Y to the sewer main at G71F06R.",
).track_as_metric()

BELLINGE_FLOOD_VOLUME_METRIC = signal.compose(
    name="flood_volume",
    signals=(
        signal.system().routing_stats("flooding"),
    ),
    input_temporal="cumulative",
    time_transform="delta",
    aggregation="sum",
    negative_handling="clamp_zero",
    unit="m3",
    description="System-wide SWMM flooding volume during the current control step.",
).track_as_metric()

BELLINGE_METRICS = (
    BELLINGE_CSO_VOLUME_METRIC,
    BELLINGE_PUMPBACK_VOLUME_METRIC,
    BELLINGE_FLOOD_VOLUME_METRIC,
)


def build_bellinge_metrics() -> tuple[MetricSpec, ...]:
    """Return the named task metrics used by the Bellinge example."""
    return BELLINGE_METRICS


# 4. Rewards.

def build_bellinge_default_cso_reward(
    *,
    reward_scale: float = BELLINGE_DEFAULT_REWARD_SCALE,
    cso_weight: float = 1.0,
    action_delta_weight: float = 0.0,
) -> WeightedStepPenaltySpec:
    """Return the standard Bellinge reward for the first example.

    The initial task is intentionally narrow: minimize CSO volume from the
    basin outlet, with an optional small penalty on action changes.
    """
    return reward.weighted_step_penalty(
        weights={"cso_volume": float(cso_weight)},
        scale=float(reward_scale),
        action_delta_weight=float(action_delta_weight),
    )


def build_bellinge_floodpen_reward(
    *,
    reward_scale: float,
    cso_weight: float,
    flood_weight: float,
    action_delta_weight: float,
) -> WeightedStepPenaltySpec:
    """Return the Bellinge flood-penalty reward.

    This keeps `cso_volume` as the primary task metric and adds
    `flood_volume` as an extra penalty when the experiment should also
    discourage broader system flooding.
    """
    return reward.weighted_step_penalty(
        weights={
            "cso_volume": float(cso_weight),
            "flood_volume": float(flood_weight),
        },
        scale=float(reward_scale),
        action_delta_weight=float(action_delta_weight),
    )


# 5. Extra logging surfaces.

def build_bellinge_step_info_signal_refs() -> list[str]:
    """Return extra per-step logging signals beyond the observation spec."""
    return [
        signal.node("G71F05R").depth,
        signal.node("G71F04R").depth,
        signal.node("G71F06R").depth,
        signal.node("G71F68Y").depth,
        signal.node("G71F05R_skyl").depth,
        signal.link("G71F68Yp1").flow,
        signal.link("G71F68Yout1").flow,
        signal.system().routing_stats("flooding"),
    ]


def build_bellinge_episode_summary_signal_refs() -> list[str]:
    """Return a compact default episode-summary signal set."""
    return [
        signal.system().routing_stats("flooding"),
    ]


def _validate_bellinge_input(*, shared_root: Path, runtime_input_file: Path) -> None:
    if not shared_root.exists():
        raise FileNotFoundError(
            f"Shared root does not exist: {shared_root}. "
            "Set SWMM_PILOT_SHARED_ROOT to a shared filesystem path."
        )
    if not runtime_input_file.exists():
        raise FileNotFoundError(f"Bellinge runtime input does not exist: {runtime_input_file}")


# 6. Final scenario assembly.

def build_bellinge_scenario(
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
    reward_scale: float = BELLINGE_DEFAULT_REWARD_SCALE,
    strip_model_controls: bool = True,
    metadata: Mapping[str, Any] | None = None,
    env_options: Mapping[str, Any] | None = None,
) -> Scenario:
    """Build the public `Scenario` used by training and execution code."""
    shared_root = Path(shared_root).resolve()
    runtime_input_file = resolve_bellinge_runtime_input(
        shared_root=shared_root,
        base_input_file=base_input_file,
        strip_model_controls=strip_model_controls,
    )
    _validate_bellinge_input(shared_root=shared_root, runtime_input_file=runtime_input_file)

    resolved_control_specs = list(
        control_specs
        if control_specs is not None
        else BELLINGE_CONTROL_SPECS
    )
    resolved_metrics = tuple(metrics or BELLINGE_METRICS)
    resolved_metric_reward = metric_reward
    if resolved_metric_reward is None:
        if not any(metric_spec.name == "cso_volume" for metric_spec in resolved_metrics):
            raise ValueError(
                "Bellinge default metric_reward requires a 'cso_volume' composed signal. "
                "Pass metric_reward explicitly when overriding metrics."
            )
        resolved_metric_reward = build_bellinge_default_cso_reward(
            reward_scale=reward_scale
        )

    scenario_metadata = {
        "shared_root": str(shared_root),
        "base_input_file": str(runtime_input_file),
        "action_settings": _build_action_settings(resolved_control_specs),
        "reward_scale": float(reward_scale),
        "strip_model_controls": bool(strip_model_controls),
        "control_subsystem": "Bellinge storage pipe and basin (G71F05R / G71F04R / G71F06R / G71F68Y)",
        "paper_reference": "https://doi.org/10.5194/essd-13-4779-2021",
        "train_event_ids": tuple(event.event_id for event in train_events),
        "eval_event_ids": tuple(event.event_id for event in eval_events),
        "train_event_count": len(train_events),
        "eval_event_count": len(eval_events),
    }
    if metadata:
        scenario_metadata.update(dict(metadata))

    scenario_env_options = {
        "compute_legacy_diagnostics": False,
        "auto_configure_swmm_reporting": True,
    }
    if env_options:
        scenario_env_options.update(dict(env_options))

    return Scenario(
        inp_path=runtime_input_file,
        observation_spec=list(observation_spec or build_bellinge_observation_spec()),
        control_specs=resolved_control_specs,
        metrics=resolved_metrics,
        reward_fn=None,
        metric_reward=resolved_metric_reward,
        train_events=tuple(train_events),
        eval_events=tuple(eval_events),
        control_interval_sec=int(control_interval_sec),
        step_info_signals=list(step_info_signal_refs or build_bellinge_step_info_signal_refs()),
        episode_summary_signals=list(
            episode_summary_signal_refs or build_bellinge_episode_summary_signal_refs()
        ),
        metadata=scenario_metadata,
        env_options=scenario_env_options,
    )


__all__ = [
    "BELLINGE_CONTROL_SPECS",
    "BELLINGE_DEFAULT_REWARD_SCALE",
    "BELLINGE_EVENT_CATALOG_RELATIVE_PATH",
    "BELLINGE_INPUT_RELATIVE_PATH",
    "BELLINGE_RAIN_GAGE_IDS",
    "build_bellinge_default_cso_reward",
    "build_bellinge_episode_summary_signal_refs",
    "build_bellinge_floodpen_reward",
    "build_bellinge_metrics",
    "build_bellinge_observation_spec",
    "build_bellinge_scenario",
    "build_bellinge_step_info_signal_refs",
    "resolve_bellinge_runtime_input",
]
