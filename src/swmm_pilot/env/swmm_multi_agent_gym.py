"""Multi-agent SWMM control environment built on the SwmmGym runtime."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Sequence, TypeAlias

import numpy as np
from gymnasium import spaces

from swmm_pilot.env.control_contract import (
    ControlSpec,
    build_action_space,
    decode_action,
    resolve_control_specs,
)
from swmm_pilot.env.signal_registry import (
    extract_spec_features,
    signal_spec_key,
    spec_labels,
)
from swmm_pilot.reward_builder import WeightedStepPenaltySpec
from swmm_pilot.signal_builder import SignalDefinition
from swmm_pilot.env.swmm_gym import (
    EpisodeArtifactMode,
    RewardExtras,
    RewardFn,
    SwmmGym,
)

try:
    from ray.rllib.env.multi_agent_env import MultiAgentEnv as _RllibMultiAgentEnv
except Exception:  # pragma: no cover - Ray/RLlib is optional outside training.
    _RllibMultiAgentEnv = object


AgentRewardPayload: TypeAlias = dict[str, Any]
AgentRewardExtras: TypeAlias = dict[str, Any]
AgentRewardResult: TypeAlias = float | tuple[float, AgentRewardExtras]
AgentRewardFn: TypeAlias = Callable[[AgentRewardPayload], AgentRewardResult]


@dataclass(frozen=True)
class AgentSpec:
    """One multi-agent controller's local observation, action, and reward config."""

    agent_id: str
    observation_spec: Sequence[Any]
    control_specs: tuple[ControlSpec, ...]
    agent_reward_fn: AgentRewardFn | None = None


def combine_observation_specs(specs: Sequence[Sequence[Any]]) -> list[Any]:
    """Merge observation ref lists while preserving first-seen feature order."""
    combined: list[Any] = []
    seen: set[tuple[Any, ...]] = set()
    for spec in specs:
        for ref in spec:
            key = signal_spec_key(ref)
            if key in seen:
                continue
            seen.add(key)
            combined.append(ref)
    return combined


class SwmmMultiAgentGym(SwmmGym, _RllibMultiAgentEnv):
    """RLlib-style multi-agent SWMM control environment.

    Each agent owns its local observation spec and one or more control specs.
    All agent actions are applied to one shared SWMM simulation before the
    simulation advances by one control interval.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        inp_path: str,
        agent_specs: Sequence[AgentSpec],
        observation_spec: Sequence[Any] | None = None,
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
        shared_reward_fn: Optional[RewardFn] = None,
        metrics: Optional[Sequence[SignalDefinition]] = None,
        metric_reward: Optional[WeightedStepPenaltySpec] = None,
        reward_signal_refs: Optional[Sequence[str]] = None,
        step_info_signal_refs: Optional[Sequence[str]] = None,
        episode_summary_signal_refs: Optional[Sequence[str]] = None,
        auto_configure_swmm_reporting: bool = False,
        report_targets: Optional[Mapping[str, Sequence[str] | str]] = None,
        precip_forecast: Optional[Mapping[str, Any] | str] = None,
        cso_node_ids: Optional[Sequence[str]] = None,
    ) -> None:
        del observation_spec, control_specs
        self.agent_specs = self._resolve_agent_specs(agent_specs, discrete_steps=discrete_steps)
        self.agent_ids = [spec.agent_id for spec in self.agent_specs]
        self.possible_agents = list(self.agent_ids)
        self.agents: list[str] = []
        self.shared_reward_fn = shared_reward_fn
        self._agent_target_slices = self._build_agent_target_slices()
        self._agent_observation_labels = {
            spec.agent_id: spec_labels(spec.observation_spec)
            for spec in self.agent_specs
        }
        self._last_agent_actions: dict[str, np.ndarray | None] = {
            spec.agent_id: None for spec in self.agent_specs
        }
        self._last_agent_prev_actions: dict[str, np.ndarray | None] = {
            spec.agent_id: None for spec in self.agent_specs
        }
        self._last_agent_raw_actions: dict[str, Any] = {
            spec.agent_id: None for spec in self.agent_specs
        }

        combined_observation_spec = combine_observation_specs(
            [spec.observation_spec for spec in self.agent_specs]
        )
        flattened_control_specs = [
            target
            for spec in self.agent_specs
            for target in spec.control_specs
        ]
        super().__init__(
            inp_path=inp_path,
            observation_spec=combined_observation_spec,
            control_specs=flattened_control_specs,
            include_prev_action=include_prev_action,
            control_interval_sec=control_interval_sec,
            discrete_steps=discrete_steps,
            log_dir=log_dir,
            runtime_phase=runtime_phase,
            progress_status_dir=progress_status_dir,
            progress_heartbeat_interval_s=progress_heartbeat_interval_s,
            log_spec=log_spec,
            worker_index=worker_index,
            env_index=env_index,
            episode_artifact_mode=episode_artifact_mode,
            full_artifacts_every_n_episodes=full_artifacts_every_n_episodes,
            compute_legacy_diagnostics=compute_legacy_diagnostics,
            profile_step_timing=profile_step_timing,
            profile_step_timing_log_every=profile_step_timing_log_every,
            hotstart_path=hotstart_path,
            event_map=event_map,
            event_order=event_order,
            max_steps=max_steps,
            reward_fn=None,
            metrics=metrics,
            metric_reward=metric_reward,
            reward_signal_refs=reward_signal_refs,
            step_info_signal_refs=step_info_signal_refs,
            episode_summary_signal_refs=episode_summary_signal_refs,
            auto_configure_swmm_reporting=auto_configure_swmm_reporting,
            report_targets=report_targets,
            precip_forecast=precip_forecast,
            cso_node_ids=cso_node_ids,
        )
        self.action_spaces = {
            spec.agent_id: build_action_space(spec.control_specs)
            for spec in self.agent_specs
        }
        self.observation_spaces = {
            spec.agent_id: self._build_agent_observation_space(spec)
            for spec in self.agent_specs
        }
        self.action_space = spaces.Dict(self.action_spaces)
        self.observation_space = spaces.Dict(self.observation_spaces)

    def get_action_space(self, agent_id: str) -> spaces.Space:
        """Return one agent's action space using the RLlib MultiAgentEnv hook."""
        return self.action_spaces[agent_id]

    def get_observation_space(self, agent_id: str) -> spaces.Space:
        """Return one agent's observation space using the RLlib MultiAgentEnv hook."""
        return self.observation_spaces[agent_id]

    @staticmethod
    def _resolve_agent_specs(
        agent_specs: Sequence[AgentSpec],
        *,
        discrete_steps: int,
    ) -> list[AgentSpec]:
        if not agent_specs:
            raise ValueError("agent_specs must contain at least one agent.")
        seen: set[str] = set()
        resolved: list[AgentSpec] = []
        for spec in agent_specs:
            if not spec.agent_id:
                raise ValueError("agent_id must not be empty.")
            if spec.agent_id in seen:
                raise ValueError(f"Duplicate agent_id: {spec.agent_id!r}")
            seen.add(spec.agent_id)
            control_specs = tuple(
                resolve_control_specs(
                    spec.control_specs,
                    discrete_steps=discrete_steps,
                )
            )
            resolved.append(
                AgentSpec(
                    agent_id=spec.agent_id,
                    observation_spec=spec.observation_spec,
                    control_specs=control_specs,
                    agent_reward_fn=spec.agent_reward_fn,
                )
            )
        return resolved

    def _build_agent_target_slices(self) -> dict[str, slice]:
        slices: dict[str, slice] = {}
        offset = 0
        for spec in self.agent_specs:
            count = len(spec.control_specs)
            slices[spec.agent_id] = slice(offset, offset + count)
            offset += count
        return slices

    def _build_agent_observation_space(self, spec: AgentSpec):
        return spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(len(self._agent_observation_labels[spec.agent_id]),),
            dtype=np.float32,
        )

    def _build_reset_observation_payload(self) -> dict[str, np.ndarray]:
        """Build the reset observation payload for the multi-agent env contract."""
        self.agents = list(self.possible_agents)
        return self._get_multi_agent_obs()

    def _build_reset_info_payload(
        self,
        *,
        hotstart: Optional[str],
        event_id: Optional[str],
        observation: Any,
    ) -> dict[str, dict[str, Any]]:
        """Build per-agent reset infos from the shared reset metadata."""
        del observation
        base_info = self._build_reset_info(hotstart, event_id)
        return {
            agent_id: self._build_agent_info(agent_id, base_info)
            for agent_id in self.agent_ids
        }

    def _prepare_step_action(self, action: Any) -> tuple[Any, np.ndarray]:
        """Prepare one RLlib-style action dict for the shared step runtime."""
        action_dict = dict(action)
        decoded_by_agent = self._decode_multi_agent_action(action_dict)
        flattened_action = np.asarray(
            np.concatenate([decoded_by_agent[agent_id] for agent_id in self.agent_ids]),
            dtype=np.float32,
        )
        return action_dict, flattened_action

    def _after_step_action_applied(
        self,
        raw_action: Any,
        decoded_action: np.ndarray,
    ) -> None:
        """Cache per-agent action views after the shared runtime applies control."""
        action_dict = dict(raw_action)
        self._last_agent_actions = {
            agent_id: decoded_action[self._agent_target_slices[agent_id]].copy()
            for agent_id in self.agent_ids
        }
        self._last_agent_prev_actions = {
            agent_id: (
                self._last_prev_action[self._agent_target_slices[agent_id]].copy()
                if self._last_prev_action is not None
                else None
            )
            for agent_id in self.agent_ids
        }
        self._last_agent_raw_actions = {
            agent_id: self._serialize_action(action_dict[agent_id])
            for agent_id in self.agent_ids
        }

    def _build_step_observation_payload(self) -> dict[str, np.ndarray]:
        """Build the multi-agent observation payload for the shared step runtime."""
        return self._get_multi_agent_obs()

    def _build_step_reward_payload(
        self,
        observation: Any,
        *,
        terminated: bool,
        truncated: bool,
    ) -> tuple[dict[str, float], dict[str, RewardExtras]]:
        """Build the multi-agent reward payload for the shared step runtime."""
        return self._get_multi_agent_rewards(
            observation,
            terminated=terminated,
            truncated=truncated,
        )

    def _build_step_info_payload(
        self,
        reward_extras: Any,
    ) -> dict[str, dict[str, Any]]:
        """Build per-agent step infos from shared env diagnostics."""
        return {
            agent_id: self._build_agent_info(
                agent_id,
                self._build_step_info(reward_extras.get(agent_id)),
            )
            for agent_id in self.agent_ids
        }

    def _step_reward_for_logging(self, reward: Any, reward_extras: Any) -> float:
        """Return the env-level scalar reward used in shared step logs."""
        return self._episode_log_reward(reward, reward_extras)

    def _package_step_result(
        self,
        observation: Any,
        reward: Any,
        terminated: bool,
        truncated: bool,
        info: Any,
    ):
        """Package the shared step transition as an RLlib multi-agent result."""
        terminateds = {agent_id: terminated for agent_id in self.agent_ids}
        terminateds["__all__"] = terminated
        truncateds = {agent_id: truncated for agent_id in self.agent_ids}
        truncateds["__all__"] = truncated
        self.agents = [] if (terminated or truncated) else list(self.possible_agents)
        return observation, reward, terminateds, truncateds, info

    def _decode_multi_agent_action(self, action_dict: Mapping[str, Any]) -> dict[str, np.ndarray]:
        missing = [agent_id for agent_id in self.agent_ids if agent_id not in action_dict]
        if missing:
            raise ValueError(f"Missing actions for agents: {missing}")
        unknown = [agent_id for agent_id in action_dict if agent_id not in self.agent_ids]
        if unknown:
            raise ValueError(f"Unknown agents in action_dict: {unknown}")
        decoded: dict[str, np.ndarray] = {}
        for spec in self.agent_specs:
            decoded[spec.agent_id] = decode_action(
                action_dict[spec.agent_id],
                control_specs=spec.control_specs,
                action_space=self.action_spaces[spec.agent_id],
            )
        return decoded

    def _get_multi_agent_obs(self) -> dict[str, np.ndarray]:
        observations: dict[str, np.ndarray] = {}
        for spec in self.agent_specs:
            labels, values = extract_spec_features(self, spec.observation_spec)
            self._agent_observation_labels[spec.agent_id] = labels
            observations[spec.agent_id] = values
        return observations

    def _build_agent_info(self, agent_id: str, base_info: Mapping[str, Any]) -> dict[str, Any]:
        spec = self._get_agent_spec(agent_id)
        info = dict(base_info)
        info.update(
            {
                "agent_id": agent_id,
                "observation_labels": list(self._agent_observation_labels[agent_id]),
                "actuator_ids": [target.target_name for target in spec.control_specs],
                "control_specs": [target.as_dict() for target in spec.control_specs],
            }
        )
        return info

    def _get_multi_agent_rewards(
        self,
        observations: Mapping[str, np.ndarray],
        *,
        terminated: bool = False,
        truncated: bool = False,
    ) -> tuple[dict[str, float], dict[str, RewardExtras]]:
        shared_reward, shared_extras = self._get_shared_reward(
            observations,
            terminated=terminated,
            truncated=truncated,
        )
        rewards: dict[str, float] = {}
        extras: dict[str, RewardExtras] = {}
        for spec in self.agent_specs:
            agent_reward = 0.0
            agent_extras: RewardExtras = {}
            if spec.agent_reward_fn is not None:
                result = spec.agent_reward_fn(
                    self._build_agent_reward_payload(
                        spec.agent_id,
                        observations[spec.agent_id],
                    )
                )
                agent_reward, agent_extras = self._normalize_reward_result(result)
            rewards[spec.agent_id] = float(shared_reward + agent_reward)
            extras[spec.agent_id] = {
                **shared_extras,
                **agent_extras,
                "shared_reward": shared_reward,
                "agent_reward": agent_reward,
            }
        return rewards, extras

    @staticmethod
    def _episode_log_reward(
        rewards: Mapping[str, float],
        reward_extras: Mapping[str, RewardExtras],
    ) -> float:
        """Return an env-level reward for logs without multiplying shared reward."""
        extras = list(reward_extras.values())
        if extras and all(
            "shared_reward" in extra and "agent_reward" in extra
            for extra in extras
        ):
            shared_reward = float(extras[0]["shared_reward"])
            agent_reward = sum(float(extra["agent_reward"]) for extra in extras)
            return shared_reward + agent_reward
        return float(sum(rewards.values()))

    def _get_shared_reward(
        self,
        observations: Mapping[str, np.ndarray],
        *,
        terminated: bool = False,
        truncated: bool = False,
    ) -> tuple[float, RewardExtras]:
        metric_reward, metric_reward_extras = super()._get_reward(
            observation=None,
            terminated=terminated,
            truncated=truncated,
        )
        if self.shared_reward_fn is None:
            return metric_reward, metric_reward_extras
        payload = self._build_reward_payload()
        payload.update(
            {
                "agent_ids": list(self.agent_ids),
                "observations_by_agent": {
                    agent_id: np.asarray(obs).copy()
                    for agent_id, obs in observations.items()
                },
                "actions_by_agent": {
                    agent_id: (
                        action.copy() if action is not None else None
                    )
                    for agent_id, action in self._last_agent_actions.items()
                },
            }
        )
        callback_reward, callback_extras = self._normalize_reward_result(
            self.shared_reward_fn(payload)
        )
        return (
            metric_reward + callback_reward,
            {**metric_reward_extras, **callback_extras},
        )

    def _build_agent_reward_payload(
        self,
        agent_id: str,
        observation: np.ndarray,
    ) -> dict[str, Any]:
        labels = list(self._agent_observation_labels[agent_id])
        spec = self._get_agent_spec(agent_id)
        payload = self._build_reward_payload()
        payload.update(
            {
                "agent_id": agent_id,
                "control_specs": [target.as_dict() for target in spec.control_specs],
                "observation": np.asarray(observation).copy(),
                "observation_labels": labels,
                "observation_by_label": {
                    label: float(value)
                    for label, value in zip(labels, np.asarray(observation).tolist())
                },
                "raw_action": self._last_agent_raw_actions.get(agent_id),
                "decoded_action": (
                    self._last_agent_actions[agent_id].copy()
                    if self._last_agent_actions.get(agent_id) is not None
                    else None
                ),
                "action": (
                    self._last_agent_actions[agent_id].copy()
                    if self._last_agent_actions.get(agent_id) is not None
                    else None
                ),
                "prev_action": (
                    self._last_agent_prev_actions[agent_id].copy()
                    if self._last_agent_prev_actions.get(agent_id) is not None
                    else None
                ),
            }
        )
        return payload

    @staticmethod
    def _normalize_reward_result(result: AgentRewardResult) -> tuple[float, RewardExtras]:
        if isinstance(result, tuple) and len(result) == 2:
            reward, extras = result
            return float(reward), extras or {}
        return float(result), {}

    def _get_agent_spec(self, agent_id: str) -> AgentSpec:
        for spec in self.agent_specs:
            if spec.agent_id == agent_id:
                return spec
        raise KeyError(agent_id)

    def close(self) -> None:
        """Close the active SWMM simulation and clear active-agent state."""
        self.agents = []
        super().close()
