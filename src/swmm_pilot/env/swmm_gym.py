"""Gymnasium environment wrapper for PySWMM simulations.

This module provides a small, self-contained Gymnasium environment that
wraps a SWMM model via PySWMM. It is intended for RL training loops and
supports continuous, binary, discrete, and mixed action modes.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence, TypeAlias

import numpy as np

import gymnasium as gym
from gymnasium import spaces
from pyswmm import Links, Nodes, Simulation, Subcatchments, SystemStats

from swmm_pilot.env.errors import (
    SwmmInputPreparationError,
    SwmmSimulationStartError,
)
from swmm_pilot.env.env_contract import (
    INFO_CSO_FLOOD_VOL,
    INFO_CSO_FLOOD_VOL_DELTA,
    INFO_CONTROL_ACTION_CHANGE_COUNT,
    INFO_EVENT_ID,
    INFO_FLOOD_RATE_TOTAL,
    INFO_FLOOD_VOL_DELTA,
    INFO_FLOOD_VOL_TOTAL,
    INFO_MAX_NODE_DEPTH,
    INFO_MAX_NODE_DEPTH_ID,
    INFO_NON_CSO_FLOOD_VOL,
    INFO_NON_CSO_FLOOD_VOL_DELTA,
    INFO_SWMM_TIME,
)
from swmm_pilot.env.control_contract import (
    CONTROL_TARGET_KIND_METADATA,
    VALID_ACTION_MODES,
    ControlSpec,
    build_action_space,
    build_single_action_space,
    decode_action,
    decode_action_value,
    derive_action_mode,
    resolve_control_specs,
    space_bound,
)
from swmm_pilot.env.support.metrics import MetricManager, compile_metric_manager
from swmm_pilot.env.support.native_memory import release_native_memory_to_os
from swmm_pilot.env.support.rewards import WeightedStepPenaltyRuntime
from swmm_pilot.env.signal_registry import (
    CompiledSignal,
    normalize_signal_refs,
    normalize_attribute,
    parse_signal_reference,
    raw_signal_ref,
    SIGNAL_REGISTRY,
)
from swmm_pilot.env.support.input_preparation import prepare_reporting_input
from swmm_pilot.env.support.artifacts import (
    EpisodeArtifactMode,
    EpisodeLogState,
    EpisodeState,
    _fs_path,
    append_array_snapshot as append_episode_array_snapshot,
    bind_runtime_swmm_artifacts,
    cleanup_episode_artifacts,
    close_log_files as close_episode_log_files,
    configure_episode_logging as configure_episode_artifact_logging,
    create_runtime_swmm_artifact_path as create_episode_runtime_swmm_artifact_path,
    initialize_array_log as initialize_episode_array_log,
    initialize_episode_artifacts as initialize_episode_input_artifacts,
    open_step_log as open_episode_step_log,
    persist_swmm_artifacts as persist_episode_swmm_artifacts,
    remove_persistent_episode_artifact_bundle,
    progress_status_path as episode_progress_status_path,
    resolve_episode_artifact_mode,
    resolve_full_artifacts_every_n_episodes,
    write_progress_status as write_episode_progress_status,
    write_array_log_bundle as write_episode_array_log_bundle,
)
from swmm_pilot.env.support.precipitation_sources import (
    PrecipitationForecast,
    build_precipitation_forecast,
    load_inp_rain_gage_series,
    load_inp_rain_gage_series_for_window,
    load_inp_rain_gage_series_uncached,
    RainGageSeriesCollection,
)
from swmm_pilot.reward_builder import WeightedStepPenaltySpec
from swmm_pilot.signal_builder import SignalDefinition, as_composed_signal, as_metric_spec

LOG_SWMM_TIME = "swmm_time"
LOG_TOTAL_FLOOD_VOL = "total_flood_vol"
LOG_DELTA_TOTAL_FLOOD_VOL = "delta_total_flood_vol"
LOG_CSO_FLOOD_VOL = "cso_flood_vol"
LOG_DELTA_CSO_FLOOD_VOL = "delta_cso_flood_vol"
LOG_NON_CSO_FLOOD_VOL = "non_cso_flood_vol"
LOG_DELTA_NON_CSO_FLOOD_VOL = "delta_non_cso_flood_vol"
LOG_PRECIP_MMPH = "precip_mmph"
LOG_MAX_NODE_DEPTH = "max_node_depth"
LOG_MAX_NODE_DEPTH_ID = "max_node_depth_id"
LOG_MAX_NODE_FLOOD_VOL = "max_node_flood_vol"
LOG_MAX_NODE_FLOOD_ID = "max_node_flood_id"


RewardExtras: TypeAlias = dict[str, Any]
RewardPayload: TypeAlias = dict[str, Any]
RewardResult: TypeAlias = float | tuple[float, RewardExtras]
RewardFn: TypeAlias = Callable[[RewardPayload], RewardResult]


@dataclass
class FloodState:
    """Runtime flood metrics tracked across one episode."""

    prev_total_volume: Optional[float] = None
    prev_cso_volume: Optional[float] = None
    prev_non_cso_volume: Optional[float] = None
    prev_by_node: dict[str, float] = field(default_factory=dict)
    total_volume: float = 0.0
    delta_total_volume: float = 0.0
    cso_volume: float = 0.0
    delta_cso_volume: float = 0.0
    non_cso_volume: float = 0.0
    delta_non_cso_volume: float = 0.0
    total_rate: float = 0.0
    node_delta_by_id: dict[str, float] = field(default_factory=dict)


@dataclass
class NodePeakState:
    """Latest and episode-peak node statistics."""

    max_depth: Optional[float] = None
    max_depth_id: Optional[str] = None
    max_flood_volume: Optional[float] = None
    max_flood_id: Optional[str] = None
    episode_peak_depth: Optional[float] = None
    episode_peak_depth_id: Optional[str] = None


@dataclass
class StepTimingProfile:
    """Accumulated wall-clock timings for one episode's env.step() blocks."""

    step_count: int = 0
    totals_by_segment: dict[str, float] = field(default_factory=dict)
    max_by_segment: dict[str, float] = field(default_factory=dict)

    def reset(self) -> None:
        self.step_count = 0
        self.totals_by_segment.clear()
        self.max_by_segment.clear()

    def record(self, segment: str, elapsed_s: float) -> None:
        self.totals_by_segment[segment] = (
            self.totals_by_segment.get(segment, 0.0) + float(elapsed_s)
        )
        previous_max = self.max_by_segment.get(segment, 0.0)
        self.max_by_segment[segment] = max(previous_max, float(elapsed_s))


class SwmmGym(gym.Env):
    """Minimal SWMM control environment using PySWMM.

    The environment assumes a SWMM input file and a list of controllable
    link IDs. Each call to step() advances SWMM by a fixed control interval
    and applies actions to the specified links.
    """

    metadata = {"render_modes": []}

    @staticmethod
    def _entity_ids_from_refs(refs: Sequence[Any], entity: str) -> list[str]:
        """Extract stable unique entity ids for one entity type from signal refs."""
        seen: set[str] = set()
        ids: list[str] = []
        for ref in refs:
            signal_ref = parse_signal_reference(raw_signal_ref(ref))
            if signal_ref.entity != entity or signal_ref.entity_id is None:
                continue
            if signal_ref.entity_id in seen:
                continue
            seen.add(signal_ref.entity_id)
            ids.append(signal_ref.entity_id)
        return ids

    def __init__(
        self,
        inp_path: str,
        observation_spec: Sequence[Any] | None,
        control_specs: Sequence[ControlSpec] | None = None,
        include_prev_action: bool = False,
        control_interval_sec: int = 60,
        discrete_steps: int = 10,
        log_dir: Optional[str] = None,
        runtime_phase: Optional[str] = None,
        progress_status_dir: Optional[str] = None,
        progress_heartbeat_interval_s: Optional[float] = None,
        log_spec: Optional[Sequence[Any]] = None,
        worker_index: int = 0,
        env_index: int = 0,
        episode_artifact_mode: EpisodeArtifactMode = "summary",
        full_artifacts_every_n_episodes: int | None = None,
        compute_legacy_diagnostics: bool = True,
        profile_step_timing: bool = False,
        profile_step_timing_log_every: int = 100,
        hotstart_path: Optional[str] = None,
        event_map: Optional[dict] = None,
        event_order: Optional[Sequence[str]] = None,
        max_steps: Optional[int] = None,
        reward_fn: Optional[RewardFn] = None,
        metrics: Optional[Sequence[SignalDefinition]] = None,
        metric_reward: Optional[WeightedStepPenaltySpec] = None,
        reward_signal_refs: Optional[Sequence[str]] = None,
        step_info_signal_refs: Optional[Sequence[str]] = None,
        episode_summary_signal_refs: Optional[Sequence[str]] = None,
        auto_configure_swmm_reporting: bool = False,
        report_targets: Optional[Mapping[str, Sequence[str] | str]] = None,
        precip_forecast: Optional[Mapping[str, Any] | str] = None,
        cso_node_ids: Optional[Sequence[str]] = None,
        *,
        action_encoding: str = "per_target",
    ) -> None:
        """Initialize the environment configuration.

        Args:
            inp_path: Path to the SWMM input file (.inp).
            observation_spec: Explicit flat-feature observation signal refs.
            control_specs: Structured ordered control specs that define the
                canonical action and logging contract for the env.
            include_prev_action: Include previous action in reward payloads.
            control_interval_sec: SWMM step size per environment step.
            discrete_steps: Number of steps when deriving discrete setpoints.
            log_dir: Optional directory for per-episode CSV logs.
            runtime_phase: Optional runtime partition label such as `train` or
                `eval`. RLlib-backed runs use this to suppress accidental eval
                artifact writes outside scheduled evaluation iterations.
            log_spec: Optional explicit logging signal refs for CSV/NPZ logging.
            worker_index: Optional RLlib worker index for log naming.
            env_index: Optional vector env index for log naming.
            episode_artifact_mode: Per-episode artifact persistence mode.
                `none` writes no episode artifacts, `summary` writes CSV
                summaries every episode and optional full artifact bundles every
                N episodes, and `full` writes full artifacts every episode.
            full_artifacts_every_n_episodes: Optional full-artifact sampling
                cadence used only when `episode_artifact_mode="summary"`.
            hotstart_path: Optional single hotstart file for every episode.
            event_map: Optional mapping of event_id -> {inp_path, hotstart_path}.
            event_order: Optional event_id order for cycling through event_map.
            max_steps: Optional cap on episode length.
            reward_fn: Optional callback for computing reward. It receives a
                step payload dict and may return either a float reward or a
                `(reward, extras)` tuple whose extras are merged into `info`.
            metrics: Optional composed signals and promoted metrics computed
                from scalar signals. Plain `signal.compose(...)` definitions are
                available to `metric_reward` but are not auto-tracked. Use
                `signal.compose(...).track_as_metric(...)` when the value should also
                appear in env info and RLlib tracking.
            metric_reward: Optional metric-driven reward specification. This is
                mutually exclusive with ``reward_fn``.
            reward_signal_refs: Optional PySWMM-shaped scalar signal refs to
                resolve into the reward payload under `payload["signals"]`.
            step_info_signal_refs: Optional PySWMM-shaped scalar signal refs to
                append to each step `info` payload.
            episode_summary_signal_refs: Optional PySWMM-shaped scalar signal
                refs to append to the final episode summary payload.
            auto_configure_swmm_reporting: When true, create a temporary INP with
                `[REPORT]` entries rewritten to match the training-used object
                subset implied by the active signal refs.
            report_targets: Optional explicit `[REPORT]` target overrides keyed
                by `NODES`, `LINKS`, or `SUBCATCHMENTS`. Values may be `"ALL"`,
                `"NONE"`, or an explicit sequence of ids.
            precip_forecast: Optional precipitation forecast config. Supported
                sources are `"inp_perfect"` and `"csv"`.
            action_encoding: How multiple control targets are exposed in the
                public action space. ``"per_target"`` keeps the default
                per-target spaces; ``"joint_discrete"`` exposes one categorical
                action for all binary/discrete target combinations.
        """
        # Store user configuration for later resets and steps.
        self.inp_path = inp_path
        self.control_specs_input = list(control_specs or ())
        self.action_encoding = str(action_encoding)
        self.include_prev_action = bool(include_prev_action)
        self.observation_spec = self._resolve_feature_refs(observation_spec, required=True)
        self.log_spec = self._resolve_feature_refs(log_spec, required=False)
        self.metrics = tuple(metrics or ())
        self._metric_signal_specs = tuple(as_composed_signal(spec) for spec in self.metrics)
        self._promoted_metrics = tuple(
            metric
            for spec in self.metrics
            for metric in (as_metric_spec(spec),)
            if metric is not None
        )
        self.reward_signal_refs = self._normalize_signal_refs(reward_signal_refs)
        self.step_info_signal_refs = self._normalize_signal_refs(step_info_signal_refs)
        self.episode_summary_signal_refs = self._normalize_signal_refs(episode_summary_signal_refs)
        self._metric_signal_refs = [
            source
            for spec in self._metric_signal_specs
            for source in spec.sources
        ]
        self.past_rain_windows_min = self._collect_requested_past_rain_windows(
            self.observation_spec,
            self.log_spec,
            self._metric_signal_refs,
            self.reward_signal_refs,
            self.step_info_signal_refs,
            self.episode_summary_signal_refs,
        )
        self.forecast_horizons_min = self._collect_requested_forecast_horizons(
            self.observation_spec,
            self.log_spec,
            self._metric_signal_refs,
            self.reward_signal_refs,
            self.step_info_signal_refs,
            self.episode_summary_signal_refs,
        )
        self.control_interval_sec = int(control_interval_sec)
        self.discrete_steps = int(discrete_steps)
        self.log_dir = log_dir
        self.runtime_phase = runtime_phase
        self.progress_status_dir = progress_status_dir
        self.progress_heartbeat_interval_s = (
            None
            if progress_heartbeat_interval_s is None
            else float(progress_heartbeat_interval_s)
        )
        self.worker_index = int(worker_index)
        self.env_index = int(env_index)
        self.episode_artifact_mode = resolve_episode_artifact_mode(
            episode_artifact_mode=episode_artifact_mode,
        )
        self.full_artifacts_every_n_episodes = resolve_full_artifacts_every_n_episodes(
            episode_artifact_mode=self.episode_artifact_mode,
            full_artifacts_every_n_episodes=full_artifacts_every_n_episodes,
        )
        self.compute_legacy_diagnostics = bool(compute_legacy_diagnostics)
        self.profile_step_timing = bool(profile_step_timing)
        self.profile_step_timing_log_every = int(profile_step_timing_log_every)
        self.hotstart_path = hotstart_path
        self.event_map = event_map
        self.event_order = list(event_order) if event_order is not None else None
        self.max_steps = max_steps
        if reward_fn is not None and metric_reward is not None:
            raise ValueError("Configure either reward_fn or metric_reward, not both.")
        self.reward_fn = reward_fn
        self.metric_reward = metric_reward
        self.auto_configure_swmm_reporting = bool(auto_configure_swmm_reporting)
        self.report_targets = dict(report_targets or {})
        self.precip_forecast_config = precip_forecast
        self.cso_node_ids = tuple(str(item) for item in (cso_node_ids or ()))
        self._step_metric_names = tuple(
            metric.name
            for metric in self._promoted_metrics
        )
        self._episode_metric_names = tuple(
            metric.name
            for metric in self._promoted_metrics
        )
        self.reporting_signal_refs = self._build_reporting_signal_refs()

        if self.profile_step_timing_log_every < 1:
            raise ValueError("profile_step_timing_log_every must be >= 1.")

        self.control_specs = self._resolve_control_specs()
        self.control_link_ids = [spec.target_name for spec in self.control_specs]
        self.actuators = list(self.control_link_ids)
        self._action_modes_per_target = [spec.action_mode for spec in self.control_specs]
        self._env_action_mode = self._derive_env_action_mode()

        # Runtime handles created on reset().
        self._sim: Optional[Simulation] = None
        self._nodes: Optional[Nodes] = None
        self._links: Optional[Links] = None
        self._subcatchments: Optional[list] = None
        self._system_stats: Optional[SystemStats] = None
        self._all_node_ids: list[str] = []
        self._step_count = 0
        self._episode_count = 0
        self._lifetime_step_count = 0
        self._flood_state = FloodState()
        self._prev_action: Optional[np.ndarray] = None
        self._last_action: Optional[np.ndarray] = None
        self._last_prev_action: Optional[np.ndarray] = None
        self._last_raw_action: Any = None
        self._rain_history: list[float] = []
        self._rain_cumulative_depth_mm = 0.0
        self._precip_forecast: PrecipitationForecast | None = None
        self._rain_gage_series: RainGageSeriesCollection | None = None
        self._log_state = EpisodeLogState()
        self._peak_state = NodePeakState()
        self._last_info: Optional[dict] = None
        self._episode_state = EpisodeState()
        self._obs_feature_labels: list[str] = []
        self._log_feature_labels: list[str] = []
        self._metric_manager: MetricManager | None = compile_metric_manager(self.metrics)
        self._metric_reward_runtime: WeightedStepPenaltyRuntime | None = (
            WeightedStepPenaltyRuntime(metric_reward)
            if metric_reward is not None
            else None
        )
        self._current_metrics: dict[str, float] = (
            self._metric_manager.zero_metrics()
            if self._metric_manager is not None
            else {}
        )
        self._step_timing_profile = StepTimingProfile()
        self._last_sim_time: Any = None
        self._last_progress_heartbeat_at = 0.0
        self.obs_nodes = self._entity_ids_from_refs(self.observation_spec, "node")
        self.obs_links = self._entity_ids_from_refs(self.observation_spec, "link")
        self.obs_raingages = self._entity_ids_from_refs(self.observation_spec, "raingage")
        self.log_observation_node_ids = self._entity_ids_from_refs(self.log_spec, "node")
        self.log_observation_link_ids = self._entity_ids_from_refs(self.log_spec, "link")
        self.log_observation_raingage_ids = self._entity_ids_from_refs(self.log_spec, "raingage")
        self._compiled_observation_signals = SIGNAL_REGISTRY.compile_many(self.observation_spec)
        self._compiled_log_signals = SIGNAL_REGISTRY.compile_many(self.log_spec)
        self._compiled_reward_signals = SIGNAL_REGISTRY.compile_many(self.reward_signal_refs)
        self._compiled_step_info_signals = SIGNAL_REGISTRY.compile_many(self.step_info_signal_refs)
        self._compiled_episode_summary_signals = SIGNAL_REGISTRY.compile_many(self.episode_summary_signal_refs)
        self._obs_feature_labels = [signal.label for signal in self._compiled_observation_signals]
        self._log_feature_labels = [signal.label for signal in self._compiled_log_signals]
        self._validate_metric_reward()

        self._action_modes_per_link = list(self._action_modes_per_target)
        self.action_space = self._build_action_space()
        self.observation_space = self._build_observation_space()

    @staticmethod
    def _resolve_feature_refs(
        spec: Sequence[Any] | None,
        *,
        required: bool,
    ) -> list[Any]:
        """Resolve one feature spec into normalized signal refs."""
        if spec is None:
            if required:
                raise ValueError("observation_spec must be provided.")
            return []
        return [
            SIGNAL_REGISTRY.compile(ref).transform
            or normalize_signal_refs([ref])[0]
            for ref in spec
        ]

    @staticmethod
    def _normalize_signal_refs(refs: Optional[Sequence[Any]]) -> list[str]:
        """Validate and normalize configured PySWMM-style signal references."""
        if refs is None:
            return []
        return normalize_signal_refs(refs)

    @staticmethod
    def _collect_requested_past_rain_windows(
        *ref_groups: Sequence[Any],
    ) -> list[int]:
        """Collect dynamic past-rainfall windows requested by signal refs."""
        windows: set[int] = set()
        for refs in ref_groups:
            for ref in refs:
                signal_ref = parse_signal_reference(raw_signal_ref(ref))
                if signal_ref.entity != "system":
                    continue
                parsed = normalize_attribute("system", signal_ref.raw_attribute)
                if parsed.canonical_name == "rainfall_past_window" and parsed.window_min is not None:
                    windows.add(int(parsed.window_min))
        return sorted(windows)

    @staticmethod
    def _collect_requested_forecast_horizons(
        *ref_groups: Sequence[Any],
    ) -> list[int]:
        """Collect dynamic forecast horizons requested by signal refs."""
        horizons: set[int] = set()
        for refs in ref_groups:
            for ref in refs:
                signal_ref = parse_signal_reference(raw_signal_ref(ref))
                if signal_ref.entity != "system":
                    continue
                parsed = normalize_attribute("system", signal_ref.raw_attribute)
                if parsed.canonical_name == "rainfall_forecast_window" and parsed.window_min is not None:
                    horizons.add(int(parsed.window_min))
        return sorted(horizons)

    def _build_observation_space(self):
        """Build the flat feature observation space."""
        feature_count = len(self._obs_feature_labels)
        lows = np.full(feature_count, -np.inf, dtype=np.float32)
        highs = np.full(feature_count, np.inf, dtype=np.float32)
        for index, signal in enumerate(self._compiled_observation_signals):
            if signal.transform is None or signal.transform.clip is None:
                continue
            low, high = signal.transform.clip
            if low is not None:
                lows[index] = float(low)
            if high is not None:
                highs[index] = float(high)
        return spaces.Box(
            low=lows,
            high=highs,
            shape=(feature_count,),
            dtype=np.float32,
        )

    def _resolve_control_specs(self) -> list[ControlSpec]:
        """Resolve and validate the canonical control-spec list."""
        return resolve_control_specs(
            self.control_specs_input,
            discrete_steps=self.discrete_steps,
        )

    def _validate_control_spec(self, spec: ControlSpec) -> ControlSpec:
        """Validate one control spec and normalize tuple fields."""
        return resolve_control_specs(
            [spec],
            discrete_steps=self.discrete_steps,
        )[0]

    def _derive_env_action_mode(self) -> str:
        """Return a coarse env action-mode family derived from control specs."""
        return derive_action_mode(self.control_specs)

    @staticmethod
    def _space_bound(value: Optional[float], default: float) -> float:
        """Convert an optional scalar bound into a Box-compatible float."""
        return space_bound(value, default)

    def _build_single_action_space(self, spec: ControlSpec):
        """Build the gym action space for one control spec."""
        return build_single_action_space(spec)

    def _build_action_space(self):
        """Build the env action space from the canonical control specs."""
        return build_action_space(
            self.control_specs,
            action_encoding=self.action_encoding,
        )

    def _build_units_info(self) -> dict[str, Any]:
        """Return the stable unit metadata exposed in reset/step info payloads."""
        system_units = getattr(self._sim, "system_units", None)
        flow_units = getattr(self._sim, "flow_units", None)
        depth_units = "ft" if system_units == "US" else "m" if system_units == "SI" else None
        return {
            "system_units": system_units,
            "flow_units": flow_units,
            "depth_units": depth_units,
        }

    def _resolve_compiled_signals(self, compiled: Sequence[CompiledSignal]) -> dict[str, float]:
        """Resolve compiled scalar signals into a mapping keyed by signal label."""
        return SIGNAL_REGISTRY.resolve_dict(self, compiled)

    def _build_reporting_signal_refs(self) -> tuple[str, ...]:
        """Return the signal refs that should drive SWMM report-target selection."""
        merged: list[str] = []
        seen: set[str] = set()

        def _append(refs: Sequence[Any] | None) -> None:
            if refs is None:
                return
            for ref in refs:
                raw_ref = raw_signal_ref(ref)
                if raw_ref in seen:
                    continue
                seen.add(raw_ref)
                merged.append(raw_ref)

        _append(self.observation_spec)
        _append(self.log_spec)
        _append(self.reward_signal_refs)
        _append(self.step_info_signal_refs)
        _append(self.episode_summary_signal_refs)
        _append(self._metric_signal_refs)
        return tuple(merged)

    def _prepare_reporting_inp(
        self,
        inp_path: str,
        input_overrides: Optional[Mapping[str, Any]] = None,
    ) -> str:
        """Return the original INP or a temporary copy with patched reporting."""
        prepared = prepare_reporting_input(
            inp_path=inp_path,
            observation_spec=self.observation_spec,
            log_spec=self.log_spec,
            signal_refs=self.reporting_signal_refs,
            report_targets=self.report_targets,
            auto_configure=self.auto_configure_swmm_reporting,
            artifact_base_path=self._log_state.base_path,
            input_overrides=input_overrides,
        )
        self._episode_state.patched_inp_path = prepared.patched_inp_path
        self._episode_state.transient_artifact_paths.extend(
            prepared.transient_artifact_paths
        )
        return prepared.run_inp_path

    @staticmethod
    def _resolve_event_window(
        input_overrides: Optional[Mapping[str, Any]],
    ) -> tuple[str | None, str | None]:
        """Extract the configured SWMM start/end datetimes for one event."""
        if not input_overrides:
            return None, None
        options = input_overrides.get("options")
        if not isinstance(options, Mapping):
            return None, None

        def _parse(date_key: str, time_key: str) -> str | None:
            raw_date = options.get(date_key)
            raw_time = options.get(time_key)
            if not raw_date or not raw_time:
                return None
            try:
                return datetime.strptime(
                    f"{raw_date} {raw_time}",
                    "%m/%d/%Y %H:%M:%S",
                ).isoformat()
            except Exception:
                return None

        return _parse("START_DATE", "START_TIME"), _parse("END_DATE", "END_TIME")

    def _progress_fraction(self) -> float | None:
        """Return completed fraction of the active event window, if known."""
        current_time = getattr(self._sim, "current_time", None)
        if current_time is None:
            return None
        if not self._episode_state.window_start or not self._episode_state.window_end:
            return None
        try:
            window_start = datetime.fromisoformat(self._episode_state.window_start)
            window_end = datetime.fromisoformat(self._episode_state.window_end)
        except ValueError:
            return None
        total_seconds = float((window_end - window_start).total_seconds())
        if total_seconds <= 0.0:
            return None
        elapsed_seconds = float((current_time - window_start).total_seconds())
        return float(np.clip(elapsed_seconds / total_seconds, 0.0, 1.0))

    def _write_progress_status(
        self,
        status: str,
        *,
        force: bool = False,
        error: str | None = None,
    ) -> None:
        """Persist one per-worker runtime heartbeat for live monitoring."""
        if not self.progress_status_dir:
            return
        now = time.monotonic()
        if (
            not force
            and self.progress_heartbeat_interval_s is not None
            and (now - self._last_progress_heartbeat_at) < self.progress_heartbeat_interval_s
        ):
            return
        current_time = getattr(self._sim, "current_time", None)
        progress_fraction = self._progress_fraction()
        payload = {
            "worker_index": int(self.worker_index),
            "env_index": int(self.env_index),
            "status": str(status),
            "event_id": self._episode_state.current_event_id,
            "episode_count": int(self._episode_count),
            "step_count": int(self._step_count),
            "lifetime_step_count": int(self._lifetime_step_count),
            "swmm_time": (
                current_time.isoformat()
                if current_time is not None and hasattr(current_time, "isoformat")
                else None
            ),
            "window_start": self._episode_state.window_start,
            "window_end": self._episode_state.window_end,
            "progress_fraction": progress_fraction,
            "progress_percent": (
                None if progress_fraction is None else float(progress_fraction * 100.0)
            ),
            "last_update_wall_time": time.time(),
            "episode_artifact_mode": self.episode_artifact_mode,
            "metrics": dict(self._current_metrics),
            "error": error,
        }
        status_path = episode_progress_status_path(
            self.progress_status_dir,
            worker_index=self.worker_index,
            env_index=self.env_index,
        )
        write_episode_progress_status(status_path, payload)
        self._last_progress_heartbeat_at = now

    def _build_core_step_info(self) -> dict[str, Any]:
        """Return the env-owned step diagnostics shared by reset and step."""
        info = {
            INFO_SWMM_TIME: getattr(self._sim, "current_time", None),
            INFO_EVENT_ID: self._episode_state.current_event_id,
            INFO_FLOOD_VOL_TOTAL: self._flood_state.total_volume,
            INFO_FLOOD_VOL_DELTA: self._flood_state.delta_total_volume,
            INFO_FLOOD_RATE_TOTAL: self._flood_state.total_rate,
            INFO_CSO_FLOOD_VOL: self._flood_state.cso_volume,
            INFO_CSO_FLOOD_VOL_DELTA: self._flood_state.delta_cso_volume,
            INFO_NON_CSO_FLOOD_VOL: self._flood_state.non_cso_volume,
            INFO_NON_CSO_FLOOD_VOL_DELTA: self._flood_state.delta_non_cso_volume,
            INFO_MAX_NODE_DEPTH: self._peak_state.max_depth,
            INFO_MAX_NODE_DEPTH_ID: self._peak_state.max_depth_id,
            INFO_CONTROL_ACTION_CHANGE_COUNT: self._control_action_change_count(),
        }
        if self._metric_manager is not None:
            info["metrics"] = self._exposed_step_metrics()
            info["episode_metrics"] = self._exposed_episode_metrics()
        info.update(self._build_units_info())
        if self._compiled_step_info_signals:
            info.update(self._resolve_compiled_signals(self._compiled_step_info_signals))
        return info

    def _control_action_change_count(self) -> float:
        """Return how many controlled target settings changed this step."""
        if self._last_action is None or self._last_prev_action is None:
            return 0.0
        current = np.asarray(self._last_action, dtype=np.float32)
        previous = np.asarray(self._last_prev_action, dtype=np.float32)
        if current.shape != previous.shape:
            return 0.0
        return float(np.count_nonzero(np.abs(current - previous) > 1e-9))

    def _build_reward_payload(
        self,
        observation: Optional[np.ndarray] = None,
        *,
        terminated: bool = False,
        truncated: bool = False,
    ) -> RewardPayload:
        """Build the payload passed to the optional external reward callback."""
        payload = {
            "nodes": self._nodes,
            "links": self._links,
            "step": self._step_count,
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "total_flood_vol": self._flood_state.total_volume,
            "delta_total_flood_vol": self._flood_state.delta_total_volume,
            "cso_flood_vol": self._flood_state.cso_volume,
            "delta_cso_flood_vol": self._flood_state.delta_cso_volume,
            "non_cso_flood_vol": self._flood_state.non_cso_volume,
            "delta_non_cso_flood_vol": self._flood_state.delta_non_cso_volume,
            "cso_volume": self._flood_state.cso_volume,
            "cso_volume_delta": self._flood_state.delta_cso_volume,
            "non_cso_flood_volume": self._flood_state.non_cso_volume,
            "non_cso_flood_volume_delta": self._flood_state.delta_non_cso_volume,
            "obs_nodes": list(self.obs_nodes),
            "obs_links": list(self.obs_links),
            "actuators": list(self.actuators),
            "cso_node_ids": list(self.cso_node_ids),
            "control_specs": [spec.as_dict() for spec in self.control_specs],
            "raw_action": self._last_raw_action,
            "decoded_action": self._last_action.copy() if self._last_action is not None else None,
            "action": self._last_action.copy() if self._last_action is not None else None,
            "prev_action": (
                self._last_prev_action.copy()
                if self._last_prev_action is not None
                else None
            ),
            "metrics": dict(self._current_metrics),
            "episode_metrics": (
                self._metric_manager.episode_totals()
                if self._metric_manager is not None
                else {}
            ),
        }
        if observation is not None:
            observation_values = np.asarray(observation).copy()
            observation_labels = list(self._obs_feature_labels)
            payload.update(
                {
                    "observation": observation_values,
                    "observation_labels": observation_labels,
                    "observation_by_label": {
                        label: float(value)
                        for label, value in zip(observation_labels, observation_values.tolist())
                    },
                }
            )
        if self._compiled_reward_signals:
            payload["signals"] = self._resolve_compiled_signals(self._compiled_reward_signals)
        return payload

    def _build_step_log_fieldnames(self) -> list[str]:
        """Build the header used for the env's optional per-step CSV log."""
        fieldnames = [
            "step",
            LOG_SWMM_TIME,
            "reward",
            "terminated",
            "truncated",
            LOG_TOTAL_FLOOD_VOL,
            LOG_DELTA_TOTAL_FLOOD_VOL,
            LOG_CSO_FLOOD_VOL,
            LOG_DELTA_CSO_FLOOD_VOL,
            LOG_NON_CSO_FLOOD_VOL,
            LOG_DELTA_NON_CSO_FLOOD_VOL,
            LOG_PRECIP_MMPH,
            LOG_MAX_NODE_DEPTH,
            LOG_MAX_NODE_DEPTH_ID,
            LOG_MAX_NODE_FLOOD_VOL,
            LOG_MAX_NODE_FLOOD_ID,
            "raw_action",
        ]
        for idx, target in enumerate(self.control_specs):
            fieldnames.append(f"decoded_action_{idx}_{target.target_name}")
        fieldnames.extend([f"log_{label}" for label in self._log_feature_labels])
        return fieldnames

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        """Start a new SWMM simulation and return the initial observation."""
        super().reset(seed=seed)
        self.close()
        try:
            inp_path, hotstart, event_id = self._prepare_episode_reset()
            self._start_simulation(inp_path, hotstart)
            self._reset_runtime_state()
            obs = self._build_reset_observation_payload()
            info = self._build_reset_info_payload(
                hotstart=hotstart,
                event_id=event_id,
                observation=obs,
            )
            self._last_info = info
            self._episode_count += 1
            self._write_progress_status("running", force=True)
            return self._package_reset_result(obs, info)
        except Exception as exc:
            self._write_progress_status("error", force=True, error=str(exc))
            raise

    def _build_reset_observation_payload(self) -> Any:
        """Build the reset observation payload for the public env contract."""
        return self._get_obs()

    def _build_reset_info_payload(
        self,
        *,
        hotstart: Optional[str],
        event_id: Optional[str],
        observation: Any,
    ) -> Any:
        """Build the reset info payload for the public env contract."""
        del observation
        return self._build_reset_info(hotstart, event_id)

    def _package_reset_result(self, observation: Any, info: Any):
        """Package the reset transition into the public env return shape."""
        return observation, info

    def _prepare_episode_reset(self) -> tuple[str, Optional[str], Optional[str]]:
        """Resolve event inputs and configure episode logging before reset."""
        inp_path, hotstart, event_id, forecast_path, input_overrides = self._select_event()
        self._episode_state.current_event_id = event_id
        self._episode_state.forecast_path = forecast_path
        (
            self._episode_state.window_start,
            self._episode_state.window_end,
        ) = self._resolve_event_window(input_overrides)
        self._configure_episode_logging(event_id)
        try:
            run_inp_path = self._prepare_reporting_inp(inp_path, input_overrides)
            transient_input = self._is_transient_episode_input(run_inp_path)
            self._configure_precip_forecast(
                run_inp_path,
                forecast_path,
                cacheable=not transient_input,
            )
            self._configure_rain_gage_series(
                run_inp_path,
                cacheable=not transient_input,
                source_inp_path=inp_path,
                window_start=self._episode_state.window_start,
                window_end=self._episode_state.window_end,
            )
            self._initialize_episode_artifacts(run_inp_path)
        except Exception as exc:
            raise self._build_input_preparation_error(
                inp_path=inp_path,
                hotstart=hotstart,
                event_id=event_id,
                cause=exc,
            ) from exc
        return run_inp_path, hotstart, event_id

    def _configure_precip_forecast(
        self,
        inp_path: str,
        forecast_path: Optional[str],
        *,
        cacheable: bool = True,
    ) -> None:
        """Build the precipitation forecast for the selected episode event."""
        horizon_min = max(self.forecast_horizons_min) if self.forecast_horizons_min else None
        self._precip_forecast = build_precipitation_forecast(
            self.precip_forecast_config,
            inp_path=inp_path,
            forecast_path=forecast_path,
            horizon_min=horizon_min,
            cacheable=cacheable,
        )

    def _is_transient_episode_input(self, inp_path: str) -> bool:
        """Return whether one episode input is a per-reset temporary file."""
        try:
            resolved_input = Path(inp_path).resolve()
        except Exception:
            resolved_input = Path(inp_path)
        for transient_path in self._episode_state.transient_artifact_paths:
            try:
                candidate = Path(transient_path).resolve()
            except Exception:
                candidate = Path(transient_path)
            if candidate == resolved_input:
                return True
        return False

    def _configure_rain_gage_series(
        self,
        inp_path: str,
        *,
        cacheable: bool = True,
        source_inp_path: str | None = None,
        window_start: str | None = None,
        window_end: str | None = None,
    ) -> None:
        """Load per-gage rainfall interval data for observation signals."""
        if source_inp_path and (window_start or window_end):
            self._rain_gage_series = load_inp_rain_gage_series_for_window(
                str(source_inp_path),
                window_start=window_start,
                window_end=window_end,
            )
            return
        loader = (
            load_inp_rain_gage_series
            if cacheable
            else load_inp_rain_gage_series_uncached
        )
        self._rain_gage_series = loader(str(inp_path))

    def _configure_episode_logging(self, event_id: Optional[str]) -> None:
        """Decide whether to write CSV or array logs for the new episode."""
        configure_episode_artifact_logging(
            self._log_state,
            log_dir=self.log_dir,
            episode_artifact_mode=self.episode_artifact_mode,
            runtime_phase=self.runtime_phase,
            full_artifacts_every_n_episodes=self.full_artifacts_every_n_episodes,
            episode_count=self._episode_count,
            worker_index=self.worker_index,
            env_index=self.env_index,
            event_id=event_id,
            fieldnames=self._build_step_log_fieldnames(),
        )

    def _open_step_log(self, log_path: str) -> None:
        """Open the per-step CSV log and write its header."""
        open_episode_step_log(
            self._log_state,
            log_path,
            fieldnames=self._build_step_log_fieldnames(),
        )

    def _initialize_episode_artifacts(self, inp_path: str) -> None:
        """Copy input artifacts needed for detailed episode logging."""
        initialize_episode_input_artifacts(self._log_state, inp_path)

    def _start_simulation(self, inp_path: str, hotstart: Optional[str]) -> None:
        """Create and start one SWMM simulation instance for the episode."""
        reportfile, outputfile = bind_runtime_swmm_artifacts(
            self._episode_state,
            self._log_state,
        )
        try:
            self._sim = Simulation(inp_path, reportfile=reportfile, outputfile=outputfile)
            if hotstart:
                self._sim.use_hotstart(hotstart)
            self._sim.step_advance(self.control_interval_sec)
            self._sim.start()
            self._nodes = Nodes(self._sim)
            self._links = Links(self._sim)
            self._subcatchments = list(Subcatchments(self._sim))
            self._system_stats = SystemStats(self._sim)
            self._all_node_ids = [node.nodeid for node in Nodes(self._sim)]
        except Exception as exc:
            self._close_active_simulation()
            raise self._build_simulation_start_error(
                inp_path=inp_path,
                hotstart=hotstart,
                reportfile=reportfile,
                outputfile=outputfile,
                cause=exc,
            ) from exc

    def _build_input_preparation_error(
        self,
        *,
        inp_path: str,
        hotstart: Optional[str],
        event_id: Optional[str],
        cause: Exception,
    ) -> SwmmInputPreparationError:
        """Wrap input/materialization failures with SWMM episode context."""
        details = [
            "Failed to prepare SWMM episode inputs.",
            f"event_id: {event_id or '<none>'}",
            f"input: {inp_path}",
            f"hotstart: {hotstart or '<none>'}",
            f"cause: {type(cause).__name__}: {cause}",
        ]
        return SwmmInputPreparationError(
            phase="input_preparation",
            message="\n".join(details),
        )

    def _build_simulation_start_error(
        self,
        *,
        inp_path: str,
        hotstart: Optional[str],
        reportfile: Optional[str],
        outputfile: Optional[str],
        cause: Exception,
    ) -> SwmmSimulationStartError:
        """Wrap SWMM/PySWMM startup failures with report/output context."""
        details = [
            "Failed to start SWMM simulation.",
            f"event_id: {self._episode_state.current_event_id or '<none>'}",
            f"input: {inp_path}",
            f"hotstart: {hotstart or '<none>'}",
            f"report: {reportfile or '<none>'}",
            f"output: {outputfile or '<none>'}",
            f"cause: {type(cause).__name__}: {cause}",
        ]
        report_tail = self._read_report_tail(reportfile)
        if report_tail:
            details.extend(
                [
                    "report_tail:",
                    report_tail,
                ]
            )
        return SwmmSimulationStartError(
            phase="simulation_start",
            message="\n".join(details),
        )

    def _read_report_tail(self, reportfile: Optional[str], *, max_lines: int = 20) -> str | None:
        """Return the tail of one SWMM report file, if it already exists."""
        if not reportfile:
            return None
        report_path = Path(reportfile)
        if not report_path.exists():
            return None
        try:
            lines = report_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            return None
        if not lines:
            return None
        return "\n".join(lines[-max_lines:])

    def _create_runtime_swmm_artifact_path(self, suffix: str) -> str:
        """Create a short-lived SWMM output path for the native engine."""
        return create_episode_runtime_swmm_artifact_path(self._episode_state, suffix)

    def _reset_runtime_state(self) -> None:
        """Reset per-episode metrics and caches after SWMM startup."""
        self._step_count = 0
        self._flood_state = FloodState()
        self._prev_action = np.asarray(
            [float(self._links[target.target_name].target_setting or 0.0) for target in self.control_specs],
            dtype=np.float32,
        )
        self._last_action = None
        self._last_prev_action = None
        self._last_raw_action = None
        self._peak_state = NodePeakState()
        self._last_info = None
        self._episode_state.summary = None
        self._rain_history = []
        self._rain_cumulative_depth_mm = 0.0
        self._last_sim_time = getattr(self._sim, "current_time", None)
        self._step_timing_profile.reset()
        self._update_rain_history()
        if self.compute_legacy_diagnostics:
            self._update_flood_metrics(reset=True)
            self._update_max_node_stats()
        if self._metric_manager is not None:
            self._metric_manager.reset(self)
            self._current_metrics = self._metric_manager.zero_metrics()
        else:
            self._current_metrics = {}
        if self._metric_reward_runtime is not None:
            self._metric_reward_runtime.reset()
        self._initialize_array_log()

    def _initialize_array_log(self) -> None:
        """Initialize optional per-step array logging buffers."""
        initialize_episode_array_log(self._log_state)

    def _record_step_timing(self, segment: str, started_at: float) -> None:
        """Record elapsed wall-clock time for one named step segment."""
        if not self.profile_step_timing:
            return
        self._step_timing_profile.record(segment, time.perf_counter() - started_at)

    def _maybe_log_step_timing_profile(self, *, force: bool = False) -> None:
        """Print a compact periodic timing summary for env.step()."""
        if not self.profile_step_timing:
            return
        profile = self._step_timing_profile
        if profile.step_count < 1:
            return
        if not force and (profile.step_count % self.profile_step_timing_log_every) != 0:
            return
        total_elapsed = profile.totals_by_segment.get("total", 0.0)
        if total_elapsed <= 0.0:
            return

        ordered_segments = (
            "apply_action",
            "sim_advance",
            "post_step",
            "metrics",
            "observation",
            "reward",
            "info",
            "log_and_status",
        )
        segment_parts: list[str] = []
        for segment in ordered_segments:
            segment_total = profile.totals_by_segment.get(segment, 0.0)
            if segment_total <= 0.0:
                continue
            segment_avg_ms = (segment_total / profile.step_count) * 1000.0
            segment_share = (segment_total / total_elapsed) * 100.0
            segment_max_ms = profile.max_by_segment.get(segment, 0.0) * 1000.0
            segment_parts.append(
                f"{segment} avg={segment_avg_ms:.1f}ms max={segment_max_ms:.1f}ms share={segment_share:.0f}%"
            )

        total_avg_ms = (total_elapsed / profile.step_count) * 1000.0
        event_id = self._episode_state.current_event_id or "-"
        print(
            "SWMM Step Timing "
            f"worker={self.worker_index}/{self.env_index} "
            f"event={event_id} "
            f"steps={profile.step_count} "
            f"total_avg={total_avg_ms:.1f}ms | "
            + " | ".join(segment_parts),
            flush=True,
        )

    def _build_reset_info(self, hotstart: Optional[str], event_id: Optional[str]) -> dict:
        """Build the initial info payload returned from reset()."""
        info = self._build_core_step_info()
        info.update(
            {
                "inp_path": getattr(self._sim, "input_file", None) or self.inp_path,
                "hotstart_path": hotstart,
                INFO_EVENT_ID: event_id,
                "obs_node_ids": list(self.obs_nodes),
                "obs_link_ids": list(self.obs_links),
                "actuator_ids": list(self.actuators),
                "control_specs": [target.as_dict() for target in self.control_specs],
                "episode_artifact_mode": self.episode_artifact_mode,
                "full_artifacts_every_n_episodes": self.full_artifacts_every_n_episodes,
                "reward_signal_refs": list(self.reward_signal_refs),
                "metric_names": list(self._current_metrics),
                "step_info_signal_refs": list(self.step_info_signal_refs),
                "episode_summary_signal_refs": list(self.episode_summary_signal_refs),
                "auto_configure_swmm_reporting": self.auto_configure_swmm_reporting,
                "precip_forecast_source": self._precip_forecast_source_name(),
                "precip_forecast_path": self._episode_state.forecast_path,
            }
        )
        if self._episode_state.patched_inp_path:
            info["patched_reporting_inp_path"] = self._episode_state.patched_inp_path
        if self._obs_feature_labels:
            info["observation_labels"] = list(self._obs_feature_labels)
        if self._log_feature_labels:
            info["log_labels"] = list(self._log_feature_labels)
        return info

    def _precip_forecast_source_name(self) -> str | None:
        """Return the configured precipitation forecast source name for metadata."""
        if self.precip_forecast_config is None:
            return None
        if isinstance(self.precip_forecast_config, str):
            return self.precip_forecast_config
        return self.precip_forecast_config.get("source")

    def step(self, action):
        """Apply an action, advance SWMM, and return the step tuple."""
        if self._sim is None or self._links is None or self._nodes is None:
            raise RuntimeError("Call reset() before step().")
        total_started_at = time.perf_counter()
        try:
            segment_started_at = time.perf_counter()
            raw_action, action_values = self._prepare_step_action(action)
            self._apply_action(action_values, raw_action=raw_action)
            self._after_step_action_applied(raw_action, action_values)
            self._record_step_timing("apply_action", segment_started_at)

            previous_sim_time = getattr(self._sim, "current_time", None)
            segment_started_at = time.perf_counter()
            terminated, truncated = self._advance_simulation_step()
            self._record_step_timing("sim_advance", segment_started_at)

            segment_started_at = time.perf_counter()
            self._update_post_step_state()
            self._record_step_timing("post_step", segment_started_at)

            segment_started_at = time.perf_counter()
            self._update_metrics(previous_sim_time)
            self._record_step_timing("metrics", segment_started_at)

            segment_started_at = time.perf_counter()
            obs = self._build_step_observation_payload()
            self._record_step_timing("observation", segment_started_at)

            segment_started_at = time.perf_counter()
            reward, reward_extras = self._build_step_reward_payload(
                obs,
                terminated=terminated,
                truncated=truncated,
            )
            self._record_step_timing("reward", segment_started_at)

            segment_started_at = time.perf_counter()
            info = self._build_step_info_payload(reward_extras)
            self._record_step_timing("info", segment_started_at)
            self._last_info = info
            if terminated or truncated:
                self._episode_state.summary = self._build_episode_summary()

            segment_started_at = time.perf_counter()
            self._log_step(
                raw_action,
                action_values,
                self._step_reward_for_logging(reward, reward_extras),
                terminated,
                truncated,
            )
            self._write_progress_status(
                "done" if (terminated or truncated) else "running",
                force=bool(terminated or truncated),
            )
            self._record_step_timing("log_and_status", segment_started_at)

            self._record_step_timing("total", total_started_at)
            self._step_timing_profile.step_count += 1
            self._maybe_log_step_timing_profile(force=bool(terminated or truncated))
            return self._package_step_result(
                obs,
                reward,
                terminated,
                truncated,
                info,
            )
        except Exception as exc:
            self._write_progress_status("error", force=True, error=str(exc))
            raise

    def _prepare_step_action(self, action: Any) -> tuple[Any, np.ndarray]:
        """Prepare the public action payload for the shared step runtime."""
        raw_action = action
        decoded_action = self._decode_action(raw_action)
        return raw_action, decoded_action

    def _after_step_action_applied(
        self,
        raw_action: Any,
        decoded_action: np.ndarray,
    ) -> None:
        """Hook for env adapters that need post-apply action bookkeeping."""
        del raw_action, decoded_action

    def _build_step_observation_payload(self) -> Any:
        """Build the observation payload for the shared step runtime."""
        return self._get_obs()

    def _build_step_reward_payload(
        self,
        observation: Any,
        *,
        terminated: bool,
        truncated: bool,
    ) -> tuple[Any, Any]:
        """Build the reward payload for the shared step runtime."""
        return self._get_reward(
            observation,
            terminated=terminated,
            truncated=truncated,
        )

    def _build_step_info_payload(self, reward_extras: Any) -> Any:
        """Build the info payload for the shared step runtime."""
        return self._build_step_info(reward_extras)

    def _step_reward_for_logging(self, reward: Any, reward_extras: Any) -> float:
        """Return the env-level scalar reward used in step logs."""
        del reward_extras
        return float(reward)

    def _package_step_result(
        self,
        observation: Any,
        reward: Any,
        terminated: bool,
        truncated: bool,
        info: Any,
    ):
        """Package the step transition into the public env return shape."""
        return observation, reward, terminated, truncated, info

    def _decode_action(self, action) -> np.ndarray:
        """Decode an env action into target-order control values for SWMM."""
        return decode_action(
            action,
            control_specs=self.control_specs,
            action_space=self.action_space,
            action_encoding=self.action_encoding,
        )

    def _apply_action(self, action: np.ndarray, *, raw_action: Any = None) -> None:
        """Apply decoded native action values to the controlled SWMM links."""
        prev_action = self._prev_action.copy() if self._prev_action is not None else None
        for target, setting in zip(self.control_specs, action):
            self._apply_control_target(target, float(setting))
        self._last_action = action.copy()
        self._last_prev_action = prev_action
        self._last_raw_action = self._serialize_action(raw_action)
        self._prev_action = action.copy()

    @staticmethod
    def _serialize_action(action: Any) -> Any:
        """Convert action payloads to nested Python primitives for logging."""
        if action is None:
            return None
        if isinstance(action, np.ndarray):
            return action.tolist()
        if isinstance(action, (np.floating, np.integer)):
            return action.item()
        if isinstance(action, Mapping):
            return {
                str(key): SwmmGym._serialize_action(value)
                for key, value in action.items()
            }
        if isinstance(action, (list, tuple)):
            return [SwmmGym._serialize_action(item) for item in action]
        return action

    def _apply_control_target(self, target: ControlSpec, setting: float) -> None:
        """Apply one decoded native value to one controlled asset."""
        if self._links is None:
            raise RuntimeError("Control targets require link handles after reset().")
        low, high = target.bounds if target.bounds is not None else (None, None)
        if low is not None:
            setting = max(float(low), setting)
        if high is not None:
            setting = min(float(high), setting)
        kind = target.canonical_kind()
        if kind == ("conduit", "status"):
            self._apply_conduit_status(target, setting)
            return
        if kind == ("pump", "status"):
            self._apply_pump_status(target, setting)
            return
        if kind == ("pump", "setting"):
            self._apply_pump_setting(target, setting)
            return
        if kind == ("orifice", "setting"):
            self._apply_orifice_setting(target, setting)
            return
        if kind == ("weir", "setting"):
            self._apply_weir_setting(target, setting)
            return
        if kind == ("outlet", "setting"):
            self._apply_outlet_setting(target, setting)
            return
        raise ValueError(
            f"Unsupported control field at runtime: {target.asset_type}.{target.control_field}"
        )

    def _get_control_link(self, target: ControlSpec):
        """Return the PySWMM link object for one control spec."""
        if self._links is None:
            raise RuntimeError("Control targets require link handles after reset().")
        return self._links[target.target_name]

    def _write_target_setting(self, target: ControlSpec, setting: float) -> None:
        """Write a float through the current PySWMM target_setting hook."""
        link = self._get_control_link(target)
        link.target_setting = float(setting)

    def _apply_conduit_status(self, target: ControlSpec, setting: float) -> None:
        """Apply conduit open/closed status through the runtime control hook."""
        # SWMM status controls are encoded as 0/1 values, but we keep the
        # dedicated branch so conduit semantics stay separate from other targets.
        self._write_target_setting(target, float(np.clip(setting, 0.0, 1.0)))

    def _apply_pump_status(self, target: ControlSpec, setting: float) -> None:
        """Apply pump on/off status through the runtime control hook."""
        self._write_target_setting(target, float(np.clip(setting, 0.0, 1.0)))

    def _apply_pump_setting(self, target: ControlSpec, setting: float) -> None:
        """Apply a native pump setting value."""
        self._write_target_setting(target, setting)

    def _apply_orifice_setting(self, target: ControlSpec, setting: float) -> None:
        """Apply a native orifice opening setting."""
        self._write_target_setting(target, setting)

    def _apply_weir_setting(self, target: ControlSpec, setting: float) -> None:
        """Apply a native weir freeboard-related setting."""
        self._write_target_setting(target, setting)

    def _apply_outlet_setting(self, target: ControlSpec, setting: float) -> None:
        """Apply a native outlet flow-multiplier setting."""
        self._write_target_setting(target, setting)

    def _advance_simulation_step(self) -> tuple[bool, bool]:
        """Advance SWMM by one environment step and return termination flags."""
        terminated = False
        truncated = False
        try:
            next(self._sim)
        except StopIteration:
            terminated = True

        self._step_count += 1
        self._lifetime_step_count += 1
        if self.max_steps is not None and self._step_count >= self.max_steps:
            truncated = True
        return terminated, truncated

    def _update_post_step_state(self) -> None:
        """Refresh rainfall, flooding, and peak-node state after a simulation step."""
        self._update_rain_history()
        if self.compute_legacy_diagnostics:
            self._update_flood_metrics(reset=False)
            self._update_max_node_stats()
            self._update_episode_peak_depth()

    def _compute_step_dt_seconds(self, previous_time: Any, current_time: Any) -> float:
        """Return elapsed simulation time for one env step."""
        if previous_time is None or current_time is None:
            return float(self.control_interval_sec)
        try:
            dt_seconds = float((current_time - previous_time).total_seconds())
        except Exception:
            return float(self.control_interval_sec)
        return dt_seconds if dt_seconds >= 0.0 else 0.0

    def _update_metrics(self, previous_sim_time: Any) -> None:
        """Update named metrics after the simulation advanced one step."""
        if self._metric_manager is None:
            self._current_metrics = {}
            self._last_sim_time = getattr(self._sim, "current_time", None)
            return
        current_sim_time = getattr(self._sim, "current_time", None)
        dt_seconds = self._compute_step_dt_seconds(previous_sim_time, current_sim_time)
        self._current_metrics = self._metric_manager.step(self, dt_seconds)
        self._last_sim_time = current_sim_time

    def _update_episode_peak_depth(self) -> None:
        """Track the peak node depth reached anywhere in the current episode."""
        if self._peak_state.max_depth is None:
            return
        if (
            self._peak_state.episode_peak_depth is None
            or self._peak_state.max_depth > self._peak_state.episode_peak_depth
        ):
            self._peak_state.episode_peak_depth = self._peak_state.max_depth
            self._peak_state.episode_peak_depth_id = self._peak_state.max_depth_id

    def _build_step_info(self, reward_extras: Optional[RewardExtras] = None) -> dict:
        """Build the per-step info payload returned from step()."""
        info = self._build_core_step_info()
        if reward_extras:
            info.update(reward_extras)
        return info

    def _build_episode_summary(self) -> dict:
        """Build the final per-episode summary payload."""
        summary = {
            INFO_EVENT_ID: self._episode_state.current_event_id,
            "steps": self._step_count,
            INFO_FLOOD_VOL_TOTAL: self._flood_state.total_volume,
            INFO_CSO_FLOOD_VOL: self._flood_state.cso_volume,
            INFO_NON_CSO_FLOOD_VOL: self._flood_state.non_cso_volume,
            "peak_depth": self._peak_state.episode_peak_depth,
            "peak_depth_id": self._peak_state.episode_peak_depth_id,
        }
        if self._metric_manager is not None:
            summary["episode_metrics"] = self._exposed_episode_metrics()
        if self._compiled_episode_summary_signals:
            summary.update(self._resolve_compiled_signals(self._compiled_episode_summary_signals))
        return summary

    def _exposed_step_metrics(self) -> dict[str, float]:
        """Return the configured step-local metrics exposed in env info."""
        return {
            name: float(self._current_metrics.get(name, 0.0))
            for name in self._step_metric_names
        }

    def _exposed_episode_metrics(self) -> dict[str, float]:
        """Return the configured episode-level metrics exposed in env info."""
        if self._metric_manager is None:
            return {}
        episode_totals = self._metric_manager.episode_totals()
        return {
            name: float(episode_totals.get(name, 0.0))
            for name in self._episode_metric_names
        }

    def _validate_metric_reward(self) -> None:
        """Validate that metric-driven rewards reference configured metrics."""
        if self.metric_reward is None:
            return
        known_metric_names = {spec.name for spec in self._metric_signal_specs}
        unknown = sorted(
            name
            for name in self.metric_reward.weights
            if name not in known_metric_names
        )
        if unknown:
            raise ValueError(
                "metric_reward references unknown composed-signal names: "
                f"{unknown}. Configure matching signal.compose(...) or "
                "signal.compose(...).track_as_metric(...) definitions in `metrics=`."
            )

    def _get_obs(self) -> dict:
        """Build the flat feature observation from the configured spec."""
        if self._nodes is None or self._links is None:
            raise RuntimeError("Simulation not initialized.")
        labels, values = SIGNAL_REGISTRY.resolve_many(self, self._compiled_observation_signals)
        self._obs_feature_labels = labels
        return values

    def _compute_total_flood_vol(self) -> float:
        """Compute total flooding volume across all nodes."""
        if self._system_stats is not None:
            try:
                stats = self._system_stats.routing_stats
                return float(stats.get("flooding", 0.0))
            except Exception:
                pass
        total = 0.0
        for node_id in self._all_node_ids:
            total += self._nodes[node_id].statistics["flooding_volume"]
        return total

    def _compute_cso_flood_vol(self, node_ids: Iterable[str]) -> float:
        """Compute flooding volume across the provided CSO nodes."""
        total = 0.0
        for node_id in node_ids:
            total += self._nodes[node_id].statistics["flooding_volume"]
        return total

    def _compute_non_cso_flood_vol(self, cso_node_ids: Iterable[str]) -> float:
        """Compute flooding volume outside the configured CSO node set."""
        cso_node_id_set = set(cso_node_ids)
        total = 0.0
        for node_id in self._all_node_ids:
            if node_id in cso_node_id_set:
                continue
            total += self._nodes[node_id].statistics["flooding_volume"]
        return total

    def _update_flood_metrics(self, reset: bool) -> None:
        """Update cumulative and delta flooding metrics for this step."""
        if self._nodes is None:
            return

        total_flood = self._compute_total_flood_vol()
        cso_flood = (
            self._compute_cso_flood_vol(self.cso_node_ids)
            if self.cso_node_ids
            else 0.0
        )
        non_cso_flood = (
            self._compute_non_cso_flood_vol(self.cso_node_ids)
            if self.cso_node_ids
            else total_flood
        )
        total_flood_rate = self._compute_total_flood_rate()
        if self._flood_state.prev_total_volume is None or reset:
            delta_total = 0.0
        else:
            delta_total = total_flood - self._flood_state.prev_total_volume
        if self._flood_state.prev_cso_volume is None or reset:
            delta_cso = 0.0
        else:
            delta_cso = cso_flood - self._flood_state.prev_cso_volume
        if self._flood_state.prev_non_cso_volume is None or reset:
            delta_non_cso = 0.0
        else:
            delta_non_cso = non_cso_flood - self._flood_state.prev_non_cso_volume
        self._flood_state.prev_total_volume = total_flood
        self._flood_state.prev_cso_volume = cso_flood
        self._flood_state.prev_non_cso_volume = non_cso_flood
        self._flood_state.total_volume = total_flood
        self._flood_state.delta_total_volume = delta_total
        self._flood_state.cso_volume = cso_flood
        self._flood_state.delta_cso_volume = delta_cso
        self._flood_state.non_cso_volume = non_cso_flood
        self._flood_state.delta_non_cso_volume = delta_non_cso
        self._flood_state.total_rate = total_flood_rate

        self._flood_state.node_delta_by_id = {}
        tracked_nodes = set(self.obs_nodes) | set(self.log_observation_node_ids)
        for node_id in tracked_nodes:
            current = self._nodes[node_id].statistics["flooding_volume"]
            prev = self._flood_state.prev_by_node.get(node_id)
            delta = 0.0 if prev is None or reset else current - prev
            self._flood_state.prev_by_node[node_id] = current
            self._flood_state.node_delta_by_id[node_id] = delta

    def _get_system_rainfall(self) -> float:
        """Compute system-wide mean precipitation rate (mm/hour)."""
        if not self._subcatchments:
            return 0.0
        total = 0.0
        count = 0
        for subcatchment in self._subcatchments:
            try:
                total += subcatchment.rainfall
                count += 1
            except Exception:
                continue
        return total / count if count else 0.0

    def _get_raingage_rainfall(self, gage_id: str | None) -> float:
        """Return the current rainfall rate for one configured rain gage."""
        if not gage_id or self._rain_gage_series is None:
            return 0.0
        current_time = getattr(self._sim, "current_time", None)
        if current_time is None:
            return 0.0
        return float(self._rain_gage_series.rate_mm_per_hour(gage_id, current_time))

    def _get_raingage_rainfall_past_depth_mm(self, gage_id: str | None, window_min: int) -> float:
        """Return rainfall depth over one past window for one configured rain gage in mm."""
        if not gage_id or self._rain_gage_series is None or window_min <= 0:
            return 0.0
        current_time = getattr(self._sim, "current_time", None)
        if current_time is None:
            return 0.0
        return float(self._rain_gage_series.past_depth_mm(gage_id, current_time, window_min))

    def _get_rainfall_past_depth_mm(self, window_min: int) -> float:
        """Return rainfall depth over one past window in mm."""
        if window_min <= 0 or not self._rain_history:
            return 0.0
        steps = self._rain_steps_for_window(window_min)
        step_hours = float(self.control_interval_sec) / 3600.0
        return float(sum(float(value) for value in self._rain_history[-steps:]) * step_hours)

    def _get_rainfall_cumulative_depth_mm(self) -> float:
        """Return cumulative rainfall depth for the current episode in mm."""
        return float(self._rain_cumulative_depth_mm)

    def _get_rainfall_forecast_depth_mm(self, horizon_min: int) -> float:
        """Return forecast rainfall depth over one future horizon in mm."""
        if horizon_min <= 0:
            return 0.0
        if self._precip_forecast is None:
            raise RuntimeError(
                "A rainfall forecast observation was requested, but no precip_forecast "
                "source is configured."
            )
        current_time = getattr(self._sim, "current_time", None)
        if current_time is None:
            return 0.0
        return float(self._precip_forecast.depth_mm(current_time, horizon_min))

    def _rain_steps_for_window(self, window_min: int) -> int:
        """Convert a rainfall window in minutes to a step count."""
        if window_min <= 0:
            return 1
        seconds = window_min * 60
        return max(1, int(math.ceil(seconds / float(self.control_interval_sec))))

    def _update_rain_history(self) -> None:
        """Append current rainfall to history and trim to the largest requested past window."""
        rain_now = self._get_system_rainfall()
        self._rain_history.append(float(rain_now))
        self._rain_cumulative_depth_mm += float(rain_now) * (float(self.control_interval_sec) / 3600.0)
        if not self.past_rain_windows_min:
            return
        max_steps = max(self._rain_steps_for_window(w) for w in self.past_rain_windows_min)
        if len(self._rain_history) > max_steps:
            self._rain_history = self._rain_history[-max_steps:]

    def _get_time_sin_cos(self) -> list[float]:
        """Encode current simulation time as sin/cos (daily cycle)."""
        current_time = getattr(self._sim, "current_time", None)
        if current_time is None:
            return [0.0, 0.0]
        seconds = (
            current_time.hour * 3600
            + current_time.minute * 60
            + current_time.second
        )
        angle = 2.0 * math.pi * (seconds / 86400.0)
        return [math.sin(angle), math.cos(angle)]

    def _get_reward(
        self,
        observation: Optional[np.ndarray] = None,
        *,
        terminated: bool = False,
        truncated: bool = False,
    ) -> tuple[float, RewardExtras]:
        """Compute reward using the provided callback, or return 0.0."""
        if self.reward_fn is not None:
            result = self.reward_fn(
                self._build_reward_payload(
                    observation=observation,
                    terminated=terminated,
                    truncated=truncated,
                )
            )
            if isinstance(result, tuple) and len(result) == 2:
                reward, extras = result
                return float(reward), extras or {}
            return float(result), {}
        if self._metric_reward_runtime is not None:
            return self._metric_reward_runtime.step(
                self._current_metrics,
                action=self._last_action.copy() if self._last_action is not None else None,
            )
        return 0.0, {}

    def _compute_total_flood_rate(self) -> float:
        """Compute total flooding rate across all nodes (best-effort)."""
        if self._nodes is None:
            return 0.0
        total = 0.0
        for node_id in self._all_node_ids:
            node = self._nodes[node_id]
            try:
                total += float(getattr(node, "flooding", 0.0) or 0.0)
            except Exception:
                continue
        return total

    def _update_max_node_stats(self) -> None:
        """Track max depth and flooding volume across all nodes."""
        if self._nodes is None or not self._all_node_ids:
            self._peak_state.max_depth = None
            self._peak_state.max_depth_id = None
            self._peak_state.max_flood_volume = None
            self._peak_state.max_flood_id = None
            return
        max_depth = None
        max_depth_id = None
        max_flood = None
        max_flood_id = None
        for node_id in self._all_node_ids:
            node = self._nodes[node_id]
            depth = node.depth
            flood = node.statistics["flooding_volume"]
            if max_depth is None or depth > max_depth:
                max_depth = depth
                max_depth_id = node_id
            if max_flood is None or flood > max_flood:
                max_flood = flood
                max_flood_id = node_id
        self._peak_state.max_depth = max_depth
        self._peak_state.max_depth_id = max_depth_id
        self._peak_state.max_flood_volume = max_flood
        self._peak_state.max_flood_id = max_flood_id

    def _decode_action_value(self, target: ControlSpec, value) -> float:
        """Decode one env action entry into the control value applied to a target."""
        return decode_action_value(target, value)

    def _select_hotstart_path(self) -> Optional[str]:
        """Choose the hotstart file for the current episode."""
        return self.hotstart_path

    def _select_event(
        self,
    ) -> tuple[str, Optional[str], Optional[str], Optional[str], Optional[Mapping[str, Any]]]:
        """Select inp_path/hotstart for this episode.

        Priority:
        1) event_map (optionally ordered by event_order)
        2) single inp_path + hotstart_path(s)
        """
        if self.event_map:
            keys = self.event_order or list(self.event_map.keys())
            event_id = keys[self._episode_count % len(keys)]
            event_cfg = self.event_map[event_id]
            inp_path = event_cfg.get("inp_path", self.inp_path)
            hotstart = event_cfg.get("hotstart_path")
            forecast_path = event_cfg.get("forecast_path")
            input_overrides = event_cfg.get("input_overrides")
            return inp_path, hotstart, event_id, forecast_path, input_overrides
        return self.inp_path, self._select_hotstart_path(), None, None, None

    def _build_step_log_row(
        self,
        raw_action: Any,
        decoded_action: np.ndarray,
        reward: float,
        terminated: bool,
        truncated: bool,
    ) -> dict:
        """Build one CSV row for the current step log."""
        row = {
            "step": self._step_count,
            LOG_SWMM_TIME: getattr(self._sim, "current_time", None),
            "reward": reward,
            "terminated": terminated,
            "truncated": truncated,
            LOG_TOTAL_FLOOD_VOL: self._flood_state.total_volume,
            LOG_DELTA_TOTAL_FLOOD_VOL: self._flood_state.delta_total_volume,
            LOG_CSO_FLOOD_VOL: self._flood_state.cso_volume,
            LOG_DELTA_CSO_FLOOD_VOL: self._flood_state.delta_cso_volume,
            LOG_NON_CSO_FLOOD_VOL: self._flood_state.non_cso_volume,
            LOG_DELTA_NON_CSO_FLOOD_VOL: self._flood_state.delta_non_cso_volume,
            LOG_PRECIP_MMPH: self._rain_history[-1] if self._rain_history else 0.0,
            LOG_MAX_NODE_DEPTH: self._peak_state.max_depth,
            LOG_MAX_NODE_DEPTH_ID: self._peak_state.max_depth_id,
            LOG_MAX_NODE_FLOOD_VOL: self._peak_state.max_flood_volume,
            LOG_MAX_NODE_FLOOD_ID: self._peak_state.max_flood_id,
            "raw_action": json.dumps(self._serialize_action(raw_action)),
        }
        for idx, (target, setting) in enumerate(zip(self.control_specs, decoded_action)):
            row[f"decoded_action_{idx}_{target.target_name}"] = float(setting)
        labels, values = SIGNAL_REGISTRY.resolve_many(self, self._compiled_log_signals)
        self._log_feature_labels = labels
        for label, value in zip(labels, values):
            row[f"log_{label}"] = float(value)
        return row

    def _append_array_snapshot(self) -> None:
        """Append the current observation snapshot to in-memory array logs."""
        append_episode_array_snapshot(self._log_state, self._get_obs())

    def _log_step(
        self,
        raw_action: Any,
        decoded_action: np.ndarray,
        reward: float,
        terminated: bool,
        truncated: bool,
    ) -> None:
        """Write one step log row and optional array snapshot."""
        if self._log_state.writer is None or self._sim is None or self._nodes is None or self._links is None:
            return

        row = self._build_step_log_row(raw_action, decoded_action, reward, terminated, truncated)
        self._append_array_snapshot()
        self._log_state.writer.writerow(row)
        self._log_state.fp.flush()

    def _write_array_log_bundle(self) -> None:
        """Persist accumulated array snapshots to a compressed NPZ file."""
        write_episode_array_log_bundle(
            self._log_state,
            observation_labels=self._obs_feature_labels,
            actuator_ids=self.actuators,
            control_target_labels=[target.resolved_label() for target in self.control_specs],
        )

    def _close_log_files(self) -> None:
        """Close open log files and persist any deferred array outputs."""
        close_episode_log_files(
            self._log_state,
            observation_labels=self._obs_feature_labels,
            actuator_ids=self.actuators,
            control_target_labels=[target.resolved_label() for target in self.control_specs],
        )

    def _persist_swmm_artifacts(self) -> None:
        """Copy native SWMM outputs from short temp paths into artifact paths."""
        persist_episode_swmm_artifacts(self._episode_state)

    def _close_active_simulation(self) -> None:
        """Close the active simulation and drop PySWMM-backed runtime handles."""
        sim = self._sim
        if sim is not None:
            try:
                sim.close()
            except Exception:
                pass
        self._sim = None
        self._nodes = None
        self._links = None
        self._subcatchments = None
        self._system_stats = None
        self._all_node_ids = []

    def _clear_episode_runtime_refs(self) -> None:
        """Drop per-episode references that may retain SWMM-backed objects."""
        self._precip_forecast = None
        self._rain_gage_series = None
        self._last_info = None
        self._rain_history = []
        self._current_metrics = {}

    def close(self):
        """Close any open SWMM simulation."""
        had_log_base_path = self._log_state.base_path is not None
        log_base_path = self._log_state.base_path
        incomplete_episode = had_log_base_path and self._step_count == 0
        if incomplete_episode:
            self._log_state.write_arrays = False
        self._close_log_files()
        self._close_active_simulation()
        self._clear_episode_runtime_refs()
        if incomplete_episode:
            remove_persistent_episode_artifact_bundle(log_base_path)
        else:
            self._persist_swmm_artifacts()
        cleanup_episode_artifacts(
            self._episode_state,
            had_log_base_path=had_log_base_path,
        )
        release_native_memory_to_os()
