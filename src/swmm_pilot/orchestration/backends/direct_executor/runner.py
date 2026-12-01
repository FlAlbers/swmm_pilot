"""Single-job execution helpers for the direct executor backend."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from swmm_pilot.env.swmm_gym import SwmmGym
from swmm_pilot.logging.episode_logger import EpisodeLogger

from .models import ActionFn, DirectExecutorConfig, DirectExecutorIdentity, DirectExecutorJob, DirectExecutorJobResult
from .outputs import _write_episode_result_summary


def _build_zero_action(space) -> Any:
    """Return a deterministic all-zero action matching one Gym space."""
    name = space.__class__.__name__
    if name == "Box":
        return np.zeros(space.shape, dtype=space.dtype)
    if name == "MultiDiscrete":
        return np.zeros_like(space.nvec, dtype=np.int64)
    if name == "MultiBinary":
        return np.zeros(space.shape, dtype=np.int8)
    if name == "Discrete":
        return 0
    if name == "Tuple":
        return tuple(_build_zero_action(subspace) for subspace in space.spaces)
    raise ValueError(f"Unsupported action space for zero policy: {name}")


def _select_action(policy: str | ActionFn, env: SwmmGym, obs: Any, info: dict[str, Any], step: int) -> Any:
    """Resolve one action from a built-in policy name or callback."""
    if callable(policy):
        return policy(env, obs, info, step)
    if policy == "sample":
        return env.action_space.sample()
    if policy == "zero":
        return _build_zero_action(env.action_space)
    raise ValueError(f"Unsupported direct executor policy: {policy}")


def _ensure_job_env_config(
    env_config: dict[str, Any],
    *,
    output_dir: Path,
    worker_index: int,
    env_index: int,
    write_env_artifacts: bool,
) -> dict[str, Any]:
    """Build one per-job env config with isolated logging paths."""
    job_env_config = dict(env_config)
    job_env_config["worker_index"] = worker_index
    job_env_config["env_index"] = env_index
    if write_env_artifacts:
        output_dir.mkdir(parents=True, exist_ok=True)
        job_env_config["log_dir"] = str(output_dir)
        job_env_config["episode_artifact_mode"] = job_env_config.get(
            "episode_artifact_mode",
            "full",
        )
        job_env_config["full_artifacts_every_n_episodes"] = job_env_config.get(
            "full_artifacts_every_n_episodes",
        )
    return job_env_config


def _episode_summary_meta(
    identity: DirectExecutorIdentity,
    job: DirectExecutorJob,
    reset_info: dict[str, Any],
    *,
    worker_index: int,
    env_index: int,
) -> dict[str, Any]:
    """Build stable summary metadata for one episode logger."""
    meta = {
        "run_id": identity.run_id,
        "job_id": identity.job_id,
        "task_id": identity.task_id,
        "shard_index": identity.shard_index,
        "num_shards": identity.num_shards,
        "episode_id": job.episode_id,
        "event_id": reset_info.get("event_id"),
        "worker_index": worker_index,
        "env_index": env_index,
        "seed": job.seed,
    }
    meta.update(job.metadata)
    return meta


def _run_episode_job(
    job: DirectExecutorJob,
    config: DirectExecutorConfig,
    identity: DirectExecutorIdentity,
    *,
    run_dir: str,
    worker_index: int,
    env_index: int = 0,
    policy: str | ActionFn | None = None,
) -> DirectExecutorJobResult:
    """Execute one executor job end to end and return a structured result."""
    output_dir = Path(run_dir) / "episodes" / job.episode_id
    output_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = output_dir / "stdout.log"
    stderr_path = output_dir / "stderr.log"
    stdout_path.touch()
    stderr_path.touch()

    env_config = _ensure_job_env_config(
        job.env_config,
        output_dir=output_dir,
        worker_index=worker_index,
        env_index=env_index,
        write_env_artifacts=config.write_env_artifacts,
    )
    resolved_policy = policy or config.policy
    env_artifact_dir = str(output_dir) if config.write_env_artifacts else None
    step_log_path = str(output_dir / "episode_steps.csv") if config.write_episode_logs else None
    summary_log_path = str(output_dir / "episode_summary.csv") if config.write_episode_logs else None

    logger: EpisodeLogger | None = None
    env: SwmmGym | None = None
    total_reward = 0.0
    steps = 0
    terminated = False
    truncated = False
    event_id = None
    try:
        env = SwmmGym(**env_config)
        obs, reset_info = env.reset(seed=job.seed)
        event_id = reset_info.get("event_id")

        if config.write_episode_logs and step_log_path and summary_log_path:
            logger = EpisodeLogger(
                step_log_path=step_log_path,
                summary_log_path=summary_log_path,
                extra_step_fields=["swmm_time"],
                obs_labels=reset_info.get("observation_labels"),
                summary_meta=_episode_summary_meta(
                    identity,
                    job,
                    reset_info,
                    worker_index=worker_index,
                    env_index=env_index,
                ),
            )
            logger.start()

        info = reset_info
        while True:
            action = _select_action(resolved_policy, env, obs, info, steps)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += float(reward)
            if logger is not None:
                logger.log_step(
                    step=steps,
                    swmm_time=info.get("swmm_time"),
                    raw_action=action,
                    decoded_action=env._last_action.copy() if env._last_action is not None else None,
                    obs=obs,
                    reward=float(reward),
                    terminated=bool(terminated),
                    truncated=bool(truncated),
                    extra={"swmm_time": info.get("swmm_time")},
                )
            steps += 1
            if terminated or truncated:
                break

        if logger is not None:
            logger.finalize()
            logger = None
        if env is not None:
            env.close()
            env = None

        result = DirectExecutorJobResult(
            episode_id=job.episode_id,
            status="completed",
            reward=total_reward,
            steps=steps,
            terminated=bool(terminated),
            truncated=bool(truncated),
            run_id=identity.run_id,
            job_id=identity.job_id,
            task_id=identity.task_id,
            shard_index=identity.shard_index,
            num_shards=identity.num_shards,
            worker_index=worker_index,
            env_index=env_index,
            event_id=event_id,
            seed=job.seed,
            output_dir=str(output_dir),
            env_artifact_dir=env_artifact_dir,
            step_log_path=step_log_path,
            summary_log_path=summary_log_path,
            metadata=dict(job.metadata),
        )
        _write_episode_result_summary(output_dir, result)
        return result
    except Exception as exc:
        if logger is not None:
            try:
                logger.finalize()
            except Exception:
                pass
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        result = DirectExecutorJobResult(
            episode_id=job.episode_id,
            status="failed",
            reward=None,
            steps=steps,
            terminated=bool(terminated),
            truncated=bool(truncated),
            run_id=identity.run_id,
            job_id=identity.job_id,
            task_id=identity.task_id,
            shard_index=identity.shard_index,
            num_shards=identity.num_shards,
            worker_index=worker_index,
            env_index=env_index,
            event_id=event_id,
            seed=job.seed,
            output_dir=str(output_dir),
            env_artifact_dir=env_artifact_dir,
            step_log_path=step_log_path,
            summary_log_path=summary_log_path,
            error=repr(exc),
            metadata=dict(job.metadata),
        )
        _write_episode_result_summary(output_dir, result)
        return result


__all__ = [
    "_build_zero_action",
    "_ensure_job_env_config",
    "_episode_summary_meta",
    "_run_episode_job",
    "_select_action",
]
