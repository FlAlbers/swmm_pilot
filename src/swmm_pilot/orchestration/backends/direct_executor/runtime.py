"""Run-level execution helpers for the direct executor backend."""

from __future__ import annotations

import json
import multiprocessing as mp
import queue
from pathlib import Path

from .models import (
    ActionFn,
    DirectExecutorConfig,
    DirectExecutorIdentity,
    DirectExecutorJob,
    DirectExecutorRunResult,
    DirectExecutorJobResult,
)
from .outputs import (
    _write_aggregate_outputs,
    _write_episode_result_summary,
    _write_run_files,
)
from .runner import _run_episode_job


def _mp_worker_entry(
    jobs: list[DirectExecutorJob],
    config: DirectExecutorConfig,
    identity: DirectExecutorIdentity,
    run_dir: str,
    worker_index: int,
    result_queue,
) -> None:
    """Execute one worker's assigned jobs and push results to the parent."""
    for job in jobs:
        result = _run_episode_job(
            job,
            config,
            identity,
            run_dir=run_dir,
            worker_index=worker_index,
            env_index=0,
        )
        result_queue.put(result)


def _log_run_to_mlflow(
    config: DirectExecutorConfig,
    identity: DirectExecutorIdentity,
    run_result: DirectExecutorRunResult,
) -> None:
    """Optionally log aggregate direct executor artifacts to MLflow."""
    if not (config.mlflow_tracking_uri or config.mlflow_experiment):
        return
    try:
        import mlflow
    except Exception:
        return

    if config.mlflow_tracking_uri:
        mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    if config.mlflow_experiment:
        mlflow.set_experiment(config.mlflow_experiment)

    active_run = mlflow.active_run()
    started_run = False
    if active_run is None:
        mlflow.start_run(run_name=config.mlflow_run_name or identity.run_id)
        started_run = True
    try:
        mlflow.set_tags(
            {
                key: value
                for key, value in {
                    "run_id": identity.run_id,
                    "job_id": identity.job_id,
                    "task_id": identity.task_id,
                    "shard_index": identity.shard_index,
                    "num_shards": identity.num_shards,
                }.items()
                if value is not None
            }
        )
        aggregate_metrics = json.loads(Path(run_result.aggregate_metrics_path).read_text(encoding="utf-8"))
        for key, value in aggregate_metrics.items():
            if isinstance(value, (int, float)) and value is not None:
                mlflow.log_metric(key, value)
        mlflow.log_artifact(run_result.manifest_path)
        mlflow.log_artifact(run_result.config_path)
        mlflow.log_artifact(run_result.aggregate_csv_path)
        mlflow.log_artifact(run_result.aggregate_metrics_path)
    finally:
        if started_run:
            mlflow.end_run()


def _print_episode_progress(result: DirectExecutorJobResult, finished: int, total: int) -> None:
    detail = f": {result.error}" if result.error else ""
    print(f"[{finished}/{total}] {result.episode_id}: {result.status}{detail}", flush=True)


def _run_single(
    jobs: list[DirectExecutorJob],
    config: DirectExecutorConfig,
    identity: DirectExecutorIdentity,
    *,
    policy: str | ActionFn | None = None,
) -> DirectExecutorRunResult:
    """Run executor jobs sequentially in the current process."""
    run_dir = Path(config.output_root) / identity.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest_path, config_path = _write_run_files(run_dir, config, identity, jobs)
    if config.show_progress:
        print(f"{identity.run_id}: running {len(jobs)} events sequentially", flush=True)
    results: list[DirectExecutorJobResult] = []
    for job in jobs:
        result = _run_episode_job(
            job, config, identity, run_dir=str(run_dir), worker_index=0, env_index=0, policy=policy,
        )
        results.append(result)
        if config.show_progress:
            _print_episode_progress(result, len(results), len(jobs))
    aggregate_csv_path, aggregate_metrics_path = _write_aggregate_outputs(run_dir, results)
    run_result = DirectExecutorRunResult(
        run_dir=str(run_dir),
        manifest_path=str(manifest_path),
        config_path=str(config_path),
        aggregate_csv_path=str(aggregate_csv_path),
        aggregate_metrics_path=str(aggregate_metrics_path),
        results=results,
    )
    _log_run_to_mlflow(config, identity, run_result)
    return run_result


def _run_multiprocess(
    jobs: list[DirectExecutorJob],
    config: DirectExecutorConfig,
    identity: DirectExecutorIdentity,
) -> DirectExecutorRunResult:
    """Run executor jobs across multiple spawned worker processes."""
    run_dir = Path(config.output_root) / identity.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest_path, config_path = _write_run_files(run_dir, config, identity, jobs)
    if not jobs:
        aggregate_csv_path, aggregate_metrics_path = _write_aggregate_outputs(run_dir, [])
        return DirectExecutorRunResult(
            run_dir=str(run_dir),
            manifest_path=str(manifest_path),
            config_path=str(config_path),
            aggregate_csv_path=str(aggregate_csv_path),
            aggregate_metrics_path=str(aggregate_metrics_path),
            results=[],
        )

    num_workers = max(1, min(int(config.num_workers), len(jobs)))
    buckets: list[list[DirectExecutorJob]] = [[] for _ in range(num_workers)]
    for idx, job in enumerate(jobs):
        buckets[idx % num_workers].append(job)

    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()
    processes = [
        ctx.Process(
            target=_mp_worker_entry,
            args=(bucket, config, identity, str(run_dir), worker_index, result_queue),
        )
        for worker_index, bucket in enumerate(buckets)
        if bucket
    ]

    results: list[DirectExecutorJobResult] = []
    if config.show_progress:
        print(f"{identity.run_id}: running {len(jobs)} events with {num_workers} workers", flush=True)
    try:
        for process in processes:
            process.start()
        while True:
            workers_running = any(process.is_alive() for process in processes)
            try:
                result = result_queue.get(timeout=0.2) if workers_running else result_queue.get_nowait()
            except queue.Empty:
                if workers_running:
                    continue
                break
            results.append(result)
            if config.show_progress:
                _print_episode_progress(result, len(results), len(jobs))
    finally:
        for process in processes:
            if process.pid is not None:
                if process.is_alive():
                    process.terminate()
                process.join()
        result_queue.close()
    if len(results) < len(jobs):
        seen_episode_ids = {result.episode_id for result in results}
        for missing_job in jobs:
            if missing_job.episode_id in seen_episode_ids:
                continue
            missing_output_dir = run_dir / "episodes" / missing_job.episode_id
            missing_output_dir.mkdir(parents=True, exist_ok=True)
            failed = DirectExecutorJobResult(
                episode_id=missing_job.episode_id,
                status="failed",
                reward=None,
                steps=0,
                terminated=False,
                truncated=False,
                run_id=identity.run_id,
                job_id=identity.job_id,
                task_id=identity.task_id,
                shard_index=identity.shard_index,
                num_shards=identity.num_shards,
                worker_index=-1,
                env_index=0,
                event_id=None,
                seed=missing_job.seed,
                output_dir=str(missing_output_dir),
                error="Worker exited before publishing a result.",
                metadata=dict(missing_job.metadata),
            )
            _write_episode_result_summary(missing_output_dir, failed)
            results.append(failed)
            if config.show_progress:
                _print_episode_progress(failed, len(results), len(jobs))
    results.sort(key=lambda result: result.episode_id)
    aggregate_csv_path, aggregate_metrics_path = _write_aggregate_outputs(run_dir, results)
    run_result = DirectExecutorRunResult(
        run_dir=str(run_dir),
        manifest_path=str(manifest_path),
        config_path=str(config_path),
        aggregate_csv_path=str(aggregate_csv_path),
        aggregate_metrics_path=str(aggregate_metrics_path),
        results=results,
    )
    _log_run_to_mlflow(config, identity, run_result)
    return run_result


__all__ = [
    "_log_run_to_mlflow",
    "_mp_worker_entry",
    "_run_multiprocess",
    "_run_single",
]
