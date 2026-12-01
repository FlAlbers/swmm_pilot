from __future__ import annotations

"""Unit tests for RLlib callback metric aggregation helpers."""

from swmm_pilot.env.env_contract import (
    INFO_CONTROL_ACTION_CHANGE_COUNT,
    INFO_FLOOD_VOL_DELTA,
    INFO_FLOOD_VOL_TOTAL,
    INFO_PEN_ACTION_DELTA,
    INFO_PEN_ACTION_MAG,
    INFO_REWARD_ACTION_DELTA_PENALTY,
    INFO_REWARD_ACTION_MAG_PENALTY,
    INFO_REWARD_ACTION_PENALTY,
    INFO_REWARD_TASK,
    EpisodeMetricSpec,
)
from swmm_pilot.training.rllib_callbacks import (
    SwmmCallbacks,
    _log_metrics,
    build_swmm_callbacks_class,
)


class RecordingMetricsLogger:
    """Minimal MetricsLogger double that records log_value calls."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, float, dict]] = []

    def log_value(self, key, value, **kwargs) -> None:
        self.calls.append((key, value, kwargs))


def test_log_metrics_uses_explicit_sum_reducer() -> None:
    # Episode-level sum metrics should keep sum semantics explicitly instead of
    # relying on deprecated clear_on_reduce behavior in newer RLlib versions.
    logger = RecordingMetricsLogger()

    _log_metrics(
        {"reward/task_sum": -1.0},
        metric_reducers={"reward/task_sum": "sum"},
        metrics_logger=logger,
    )

    assert logger.calls == [
        ("reward/task_sum", -1.0, {"reduce": "sum"}),
    ]


def test_log_metrics_defaults_unknown_metrics_to_mean() -> None:
    logger = RecordingMetricsLogger()

    _log_metrics(
        {"event/storm_a/cso_volume": 2.5},
        metrics_logger=logger,
    )

    assert logger.calls == [
        ("event/storm_a/cso_volume", 2.5, {"reduce": "mean"}),
    ]


class EpisodeDouble:
    """Small episode double with the RLlib methods used by SwmmCallbacks."""

    def __init__(self) -> None:
        self.user_data: dict = {}
        self.episode_id = "episode-1"
        self.info: dict = {}

    def last_info_for(self) -> dict:
        return self.info


def test_swmm_callbacks_logs_episode_reward_decomposition() -> None:
    # Reward decomposition should expose both task reward and weighted action penalties.
    callbacks = SwmmCallbacks()
    episode = EpisodeDouble()
    logger = RecordingMetricsLogger()

    callbacks.on_episode_start(episode=episode)
    episode.info = {
        INFO_CONTROL_ACTION_CHANGE_COUNT: 0.0,
        INFO_REWARD_TASK: -2.0,
        INFO_REWARD_ACTION_PENALTY: -0.2,
        INFO_REWARD_ACTION_MAG_PENALTY: 0.0,
        INFO_REWARD_ACTION_DELTA_PENALTY: -0.2,
        INFO_FLOOD_VOL_TOTAL: 5.0,
        INFO_FLOOD_VOL_DELTA: 5.0,
    }
    callbacks.on_episode_step(episode=episode)
    episode.info = {
        INFO_CONTROL_ACTION_CHANGE_COUNT: 1.0,
        INFO_REWARD_TASK: -3.0,
        INFO_REWARD_ACTION_PENALTY: -0.3,
        INFO_REWARD_ACTION_MAG_PENALTY: 0.0,
        INFO_REWARD_ACTION_DELTA_PENALTY: -0.3,
        INFO_FLOOD_VOL_TOTAL: 8.0,
        INFO_FLOOD_VOL_DELTA: 3.0,
    }
    callbacks.on_episode_step(episode=episode)
    callbacks.on_episode_end(episode=episode, metrics_logger=logger)

    logged = {key: value for key, value, kwargs in logger.calls}
    assert logged["reward/task_sum"] == -5.0
    assert logged["control/action_change_count"] == 1.0
    assert logged["reward/action_penalty_sum"] == -0.5
    assert logged["reward/action_magnitude_penalty_sum"] == 0.0
    assert logged["reward/action_change_penalty_sum"] == -0.5
    assert "task/flood_volume_total" not in logged
    assert not any(key.startswith("event/") for key in logged)


class MultiAgentEpisodeDouble:
    """Episode double that mimics RLlib's nested multi-agent info storage."""

    def __init__(self) -> None:
        self.user_data: dict = {}
        self.episode_id = "multi-agent-episode-1"
        self._last_added_infos: dict = {}

    def last_info_for(self) -> dict:
        raise TypeError("agent id required")


class MultiAgentEpisodeGetInfosDouble:
    """Episode double that exposes multi-agent infos through get_infos(-1)."""

    def __init__(self) -> None:
        self.user_data: dict = {}
        self.episode_id = "multi-agent-episode-2"
        self.agent_ids = {"agent_v2", "agent_v3"}
        self._info_by_agent = {
            "agent_v2": {
                "agent_id": "agent_v2",
                "metrics": {"cso_volume": 2.5},
            },
            "agent_v3": {
                "agent_id": "agent_v3",
                "metrics": {"cso_volume": 2.5},
            },
        }

    def last_info_for(self, agent_id=None) -> dict:
        if agent_id is None:
            raise TypeError("agent id required")
        return self._info_by_agent[agent_id]

    def get_infos(self, indices=None):
        if indices == -1:
            return dict(self._info_by_agent)
        return [dict(self._info_by_agent)]


def test_swmm_callbacks_extracts_multi_agent_info_payload() -> None:
    callbacks = SwmmCallbacks()
    episode = MultiAgentEpisodeDouble()
    logger = RecordingMetricsLogger()

    callbacks.on_episode_start(episode=episode)
    episode._last_added_infos = {
        "env_0": {
            "agent_v2": {
                "agent_id": "agent_v2",
                INFO_REWARD_TASK: -4.0,
                INFO_FLOOD_VOL_TOTAL: 11.0,
                INFO_FLOOD_VOL_DELTA: 11.0,
                INFO_PEN_ACTION_MAG: 4.0,
                INFO_PEN_ACTION_DELTA: 2.0,
                INFO_CONTROL_ACTION_CHANGE_COUNT: 3.0,
                INFO_REWARD_ACTION_PENALTY: -0.5,
                INFO_REWARD_ACTION_DELTA_PENALTY: -0.5,
            },
            "agent_v3": {
                "agent_id": "agent_v3",
                INFO_REWARD_TASK: -4.0,
                INFO_FLOOD_VOL_TOTAL: 11.0,
                INFO_FLOOD_VOL_DELTA: 11.0,
                INFO_PEN_ACTION_MAG: 4.0,
                INFO_PEN_ACTION_DELTA: 2.0,
                INFO_REWARD_ACTION_PENALTY: -0.5,
                INFO_REWARD_ACTION_DELTA_PENALTY: -0.5,
            },
        },
    }
    callbacks.on_episode_step(episode=episode)
    callbacks.on_episode_end(episode=episode, metrics_logger=logger)

    logged = {key: value for key, value, kwargs in logger.calls}
    assert logged["reward/task_sum"] == -4.0
    assert "task/flood_volume_total" not in logged
    assert logged["control/action_magnitude_sum"] == 4.0
    assert logged["control/action_change_sum"] == 2.0
    assert logged["control/action_change_count"] == 3.0
    assert logged["reward/action_penalty_sum"] == -0.5
    assert logged["reward/action_change_penalty_sum"] == -0.5


def test_swmm_callbacks_supports_nested_metric_info_paths() -> None:
    callbacks_class = build_swmm_callbacks_class(
        (
            EpisodeMetricSpec("metrics.cso_volume", "metric/cso_volume", "sum", 0.0),
        )
    )
    callbacks = callbacks_class()
    episode = EpisodeDouble()
    logger = RecordingMetricsLogger()

    callbacks.on_episode_start(episode=episode)
    episode.info = {"metrics": {"cso_volume": 2.5}}
    callbacks.on_episode_step(episode=episode)
    episode.info = {"metrics": {"cso_volume": 1.5}}
    callbacks.on_episode_step(episode=episode)
    callbacks.on_episode_end(episode=episode, metrics_logger=logger)

    logged = {key: value for key, value, kwargs in logger.calls}
    assert logged["metric/cso_volume"] == 4.0


def test_swmm_callbacks_reads_multi_agent_last_env_step_infos() -> None:
    callbacks_class = build_swmm_callbacks_class(
        (
            EpisodeMetricSpec("metrics.cso_volume", "metric/cso_volume", "sum", 0.0),
        )
    )
    callbacks = callbacks_class()
    episode = MultiAgentEpisodeGetInfosDouble()
    logger = RecordingMetricsLogger()

    callbacks.on_episode_start(episode=episode)
    callbacks.on_episode_step(episode=episode)
    callbacks.on_episode_end(episode=episode, metrics_logger=logger)

    logged = {key: value for key, value, kwargs in logger.calls}
    assert logged["metric/cso_volume"] == 2.5
