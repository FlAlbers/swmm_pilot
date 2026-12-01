"""RLlib callbacks for configurable SWMM Gym episode metrics logging."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

from ray.rllib.algorithms.callbacks import DefaultCallbacks

from swmm_pilot.env.env_contract import INFO_EVENT_ID, EpisodeMetricSpec, default_rllib_episode_metrics


def _info_path_value(info: dict | None, path: str) -> float | str | None:
    """Resolve one dotted info path from a nested env-info payload."""
    if not isinstance(info, dict):
        return None
    current = info
    parts = str(path).split(".")
    for part in parts:
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def _extract_metric_info(info: dict | None, *, metric_specs: Sequence[EpisodeMetricSpec]) -> Optional[dict]:
    """Return the env-level info payload from single- or multi-agent infos."""
    if not info:
        return None
    if any(_info_path_value(info, spec.info_key) is not None for spec in metric_specs):
        return info
    for value in info.values():
        if isinstance(value, dict):
            nested = _extract_metric_info(value, metric_specs=metric_specs)
            if nested:
                return nested
    return None


def _get_last_info(episode, *, metric_specs: Sequence[EpisodeMetricSpec]) -> Optional[dict]:
    """Fetch the most recent info dict for the current episode (best-effort)."""
    if hasattr(episode, "last_info_for"):
        try:
            info = _extract_metric_info(episode.last_info_for(), metric_specs=metric_specs)
            if info:
                return info
        except TypeError:
            agent_ids = getattr(episode, "agent_ids", None)
            if agent_ids:
                for agent_id in agent_ids:
                    try:
                        info = _extract_metric_info(
                            episode.last_info_for(agent_id),
                            metric_specs=metric_specs,
                        )
                        if info:
                            return info
                    except Exception:
                        continue
    last_added = getattr(episode, "_last_added_infos", None)
    if isinstance(last_added, dict):
        info = _extract_metric_info(last_added, metric_specs=metric_specs)
        if info:
            return info
    if hasattr(episode, "get_infos"):
        try:
            infos = episode.get_infos(-1)
            if infos:
                info = _extract_metric_info(infos, metric_specs=metric_specs)
                if info:
                    return info
        except Exception:
            pass
        try:
            infos = episode.get_infos()
            if isinstance(infos, list) and infos:
                info = _extract_metric_info(infos[-1], metric_specs=metric_specs)
                if info:
                    return info
            elif infos:
                info = _extract_metric_info(infos, metric_specs=metric_specs)
                if info:
                    return info
        except Exception:
            pass
    info_map = getattr(episode, "_agent_to_last_info", None)
    if info_map:
        info = _extract_metric_info(info_map, metric_specs=metric_specs)
        if info:
            return info
    return None


def _metrics_logger_reduce_for_episode_reducer(reducer: str | None) -> str:
    """Map one episode-level reducer onto an explicit MetricsLogger reducer."""
    normalized = str(reducer or "").strip().lower()
    if normalized == "sum":
        return "sum"
    if normalized == "max":
        return "max"
    return "mean"


def _metric_reducers_by_key(
    metric_specs: Sequence[EpisodeMetricSpec],
    *,
    extra_metric_keys: Sequence[str] = (),
) -> dict[str, str]:
    """Build one metric-key -> MetricsLogger reducer mapping."""
    reducers = {
        str(spec.metric_key): _metrics_logger_reduce_for_episode_reducer(spec.reducer)
        for spec in metric_specs
        if str(spec.metric_key).strip()
    }
    for key in extra_metric_keys:
        normalized_key = str(key).strip()
        if normalized_key:
            reducers.setdefault(normalized_key, "mean")
    return reducers


def _log_metrics(
    metrics: dict,
    *,
    metric_reducers: dict[str, str] | None = None,
    metrics_logger=None,
    episode=None,
) -> None:
    """Write metrics via MetricsLogger when available (new API stack)."""
    reducers = dict(metric_reducers or {})
    if metrics_logger is not None:
        for key, value in metrics.items():
            if value is None:
                continue
            metrics_logger.log_value(
                key,
                value,
                reduce=reducers.get(str(key), "mean"),
            )
        return
    if episode is not None:
        custom_metrics = getattr(episode, "custom_metrics", None)
        if custom_metrics is not None:
            custom_metrics.update(metrics)


_USER_DATA: dict[int, dict] = {}


def _get_user_data(episode) -> dict:
    """Return a mutable per-episode dict across RLlib API versions."""
    if hasattr(episode, "user_data"):
        return episode.user_data
    key = getattr(episode, "episode_id", None)
    if key is None:
        key = id(episode)
    data = _USER_DATA.get(key)
    if data is None:
        data = {}
        _USER_DATA[key] = data
    return data


@dataclass
class EpisodeMetricAccumulator:
    """Track one episode's aggregate metrics from env info payloads."""

    values: dict[str, float | None]
    metric_specs: tuple[EpisodeMetricSpec, ...]

    @classmethod
    def create(cls, metric_specs: Sequence[EpisodeMetricSpec]) -> "EpisodeMetricAccumulator":
        """Build a fresh accumulator from the configured metric specs."""
        specs = tuple(metric_specs)
        return cls(values={spec.metric_key: spec.default for spec in specs}, metric_specs=specs)

    def update(self, info: dict) -> None:
        """Fold one env info dict into the running episode metrics."""
        for spec in self.metric_specs:
            value = _info_path_value(info, spec.info_key)
            if value is None:
                continue
            current = self.values.get(spec.metric_key)
            value = float(value)
            if spec.reducer == "sum":
                self.values[spec.metric_key] = float(current or 0.0) + value
            elif spec.reducer == "max":
                self.values[spec.metric_key] = value if current is None else max(current, value)
            else:
                self.values[spec.metric_key] = value

    def as_logged_metrics(self) -> dict:
        """Return the stable metrics payload expected by RLlib logging."""
        return dict(self.values)


class SwmmCallbacks(DefaultCallbacks):
    """Accumulate per-step info into episode-level metrics using configured specs."""

    episode_metric_specs: tuple[EpisodeMetricSpec, ...] = default_rllib_episode_metrics()
    event_metric_info_keys: tuple[str, ...] = ()

    def on_episode_start(self, *, episode, **kwargs) -> None:
        user_data = _get_user_data(episode)
        user_data["episode_metrics"] = EpisodeMetricAccumulator.create(self.episode_metric_specs)

    def on_episode_step(self, *, episode, metrics_logger=None, **kwargs) -> None:
        del metrics_logger
        info = _get_last_info(episode, metric_specs=self.episode_metric_specs)
        if not info:
            return
        user_data = _get_user_data(episode)
        accumulator = user_data.get("episode_metrics")
        if not isinstance(accumulator, EpisodeMetricAccumulator):
            accumulator = EpisodeMetricAccumulator.create(self.episode_metric_specs)
            user_data["episode_metrics"] = accumulator
        accumulator.update(info)

    def on_episode_end(self, *, episode, metrics_logger=None, **kwargs) -> None:
        user_data = _get_user_data(episode)
        accumulator = user_data.get("episode_metrics")
        metrics = (
            accumulator.as_logged_metrics()
            if isinstance(accumulator, EpisodeMetricAccumulator)
            else EpisodeMetricAccumulator.create(self.episode_metric_specs).as_logged_metrics()
        )
        last_info = _get_last_info(episode, metric_specs=self.episode_metric_specs)
        if last_info:
            event_id = str(last_info.get(INFO_EVENT_ID) or "").strip()
            if event_id:
                for info_key in self.event_metric_info_keys:
                    value = last_info.get(info_key)
                    if value is None:
                        continue
                    metrics[f"event/{event_id}/{info_key}"] = float(value)
        metric_reducers = _metric_reducers_by_key(
            self.episode_metric_specs,
            extra_metric_keys=tuple(
                key for key in metrics.keys() if str(key).startswith("event/")
            ),
        )
        _log_metrics(
            metrics,
            metric_reducers=metric_reducers,
            metrics_logger=metrics_logger,
            episode=episode,
        )
        key = getattr(episode, "episode_id", None)
        if key is None:
            key = id(episode)
        _USER_DATA.pop(key, None)


def build_swmm_callbacks_class(
    metric_specs: Sequence[EpisodeMetricSpec],
    event_metric_info_keys: Sequence[str] = (),
) -> type[SwmmCallbacks]:
    """Build one callback class bound to a concrete set of episode metric specs."""

    configured_event_metric_info_keys = tuple(str(item) for item in event_metric_info_keys)

    class ConfiguredSwmmCallbacks(SwmmCallbacks):
        episode_metric_specs = tuple(metric_specs)
        event_metric_info_keys = configured_event_metric_info_keys

    ConfiguredSwmmCallbacks.__name__ = "ConfiguredSwmmCallbacks"
    return ConfiguredSwmmCallbacks


__all__ = [
    "EpisodeMetricAccumulator",
    "SwmmCallbacks",
    "build_swmm_callbacks_class",
]
