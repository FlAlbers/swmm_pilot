"""Benchmark one Bellinge event with raw PySWMM and optional SwmmGym.

This script is intentionally small and explicit. It helps answer:

1. how long does the selected event take in plain PySWMM?
2. how much extra wall-clock cost does the `SwmmGym` wrapper add?
3. which exact event window should be opened in SWMM desktop for manual comparison?

Example:

    python scripts/dev_tests/benchmark_bellinge_event_runtime.py ^
        --event-id bellinge_20090609_1252 ^
        --mode both ^
        --repeats 3
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
from pyswmm import Simulation

REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (REPO_ROOT, REPO_ROOT / "src"):
    _path_str = str(_path)
    if _path_str not in sys.path:
        sys.path.insert(0, _path_str)

from scripts.train.bellinge_ppo_example import build_training_spec
from swmm_pilot.env.support.artifacts import _fs_path
from swmm_pilot.env.swmm_gym import SwmmGym
from swmm_pilot.orchestration import EventSpec
from swmm_pilot.swmm_input import (
    render_resolved_file_references,
    render_supported_inp_overrides,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--event-id",
        default="bellinge_20090609_1252",
        help="Event id from the Bellinge training/eval split.",
    )
    parser.add_argument(
        "--mode",
        choices=("pyswmm", "gym", "both"),
        default="both",
        help="Which runtime path to benchmark.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="How many times to run each benchmark.",
    )
    parser.add_argument(
        "--parallel-workers",
        type=int,
        default=1,
        help="How many separate processes to launch per benchmark batch.",
    )
    return parser.parse_args()


def _event_lookup() -> tuple[Any, dict[str, EventSpec]]:
    training_spec = build_training_spec(run_id="runtime_compare", training_iterations=1)
    scenario = training_spec.scenario
    events = {
        event.event_id: event
        for event in tuple(scenario.train_events) + tuple(scenario.eval_events)
    }
    return scenario, events


def _prepare_event_input(
    *,
    base_input_file: Path,
    event: EventSpec,
    target_dir: Path | None = None,
) -> Path:
    benchmark_dir = (
        Path(target_dir).resolve()
        if target_dir is not None
        else (REPO_ROOT / "runs" / "_runtime_benchmarks" / "Bellinge").resolve()
    )
    benchmark_dir.mkdir(parents=True, exist_ok=True)
    prepared_path = benchmark_dir / f"{event.event_id}.inp"

    source_text = Path(base_input_file).read_text(encoding="utf-8")
    patched_text = render_supported_inp_overrides(source_text, dict(event.overrides))
    patched_text = render_resolved_file_references(patched_text, Path(base_input_file).parent)
    prepared_path.write_text(patched_text, encoding="utf-8", newline="")
    return prepared_path


def _zero_action(space) -> Any:
    name = type(space).__name__
    if name == "Discrete":
        return 0
    if name == "MultiDiscrete":
        return np.zeros_like(space.nvec, dtype=space.dtype)
    if name == "Box":
        return np.zeros(space.shape, dtype=space.dtype)
    if name == "MultiBinary":
        return np.zeros(space.shape, dtype=space.dtype)
    if name == "Tuple":
        return tuple(_zero_action(child) for child in space.spaces)
    raise TypeError(f"Unsupported action space for zero action: {space!r}")


def _benchmark_pyswmm(
    *,
    inp_path: Path,
    control_interval_sec: int,
    runtime_dir: Path | None = None,
) -> dict[str, float]:
    started_at = time.perf_counter()
    steps = 0
    report_path = None
    output_path = None
    if runtime_dir is not None:
        runtime_dir.mkdir(parents=True, exist_ok=True)
        report_path = runtime_dir / f"{inp_path.stem}.rpt"
        output_path = runtime_dir / f"{inp_path.stem}.out"
    with Simulation(
        str(inp_path),
        reportfile=(str(report_path) if report_path is not None else None),
        outputfile=(str(output_path) if output_path is not None else None),
    ) as sim:
        sim.step_advance(int(control_interval_sec))
        for _ in sim:
            steps += 1
    elapsed_s = time.perf_counter() - started_at
    return {
        "steps": float(steps),
        "elapsed_s": elapsed_s,
        "avg_ms_per_step": (elapsed_s / max(steps, 1)) * 1000.0,
    }


def _benchmark_swmm_gym(
    *,
    scenario,
    prepared_inp_path: Path,
    event: EventSpec,
) -> dict[str, float]:
    env_config = dict(scenario.build_env_config())
    env_config.update(
        {
            "inp_path": str(prepared_inp_path),
            "event_map": {
                event.event_id: {
                    "inp_path": str(prepared_inp_path),
                    "input_overrides": dict(event.overrides),
                }
            },
            "event_order": [event.event_id],
            "episode_artifact_mode": "none",
            "log_dir": None,
            "progress_status_dir": None,
            "profile_step_timing": False,
        }
    )
    env = SwmmGym(**env_config)
    steps = 0
    started_at = time.perf_counter()
    try:
        env.reset()
        action = _zero_action(env.action_space)
        terminated = False
        truncated = False
        while not (terminated or truncated):
            _, _, terminated, truncated, _ = env.step(action)
            steps += 1
    finally:
        env.close()
    elapsed_s = time.perf_counter() - started_at
    return {
        "steps": float(steps),
        "elapsed_s": elapsed_s,
        "avg_ms_per_step": (elapsed_s / max(steps, 1)) * 1000.0,
    }


def _print_event_summary(event: EventSpec, prepared_inp_path: Path, control_interval_sec: int) -> None:
    options = dict((event.overrides or {}).get("options") or {})
    print("Bellinge runtime benchmark")
    print(f"event_id: {event.event_id}")
    print(
        "event_window: "
        f"{options.get('START_DATE')} {options.get('START_TIME')} -> "
        f"{options.get('END_DATE')} {options.get('END_TIME')}"
    )
    print(f"control_interval_sec: {control_interval_sec}")
    print(f"prepared_inp: {_fs_path(str(prepared_inp_path))}")
    print()


def _print_result(label: str, result: dict[str, float], repeat_index: int) -> None:
    print(
        f"{label} repeat={repeat_index} "
        f"elapsed_s={result['elapsed_s']:.3f} "
        f"steps={int(result['steps'])} "
        f"avg_ms_per_step={result['avg_ms_per_step']:.2f}"
    )


def _configure_single_thread_process() -> None:
    """Clamp common numeric runtimes to one thread per worker process."""
    for env_name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ[env_name] = "1"
    try:
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    except Exception:
        pass


def _run_single_benchmark(
    *,
    mode: str,
    event_id: str,
) -> dict[str, float]:
    """Worker entrypoint for one isolated runtime benchmark."""
    _configure_single_thread_process()
    scenario, events = _event_lookup()
    event = events[event_id]
    benchmark_root = (REPO_ROOT / "runs" / "_runtime_benchmarks" / "Bellinge").resolve()
    worker_dir = Path(
        tempfile.mkdtemp(
            prefix=f"{mode}_{event.event_id}_",
            dir=str(benchmark_root),
        )
    )
    try:
        prepared_inp_path = _prepare_event_input(
            base_input_file=Path(scenario.base_input_file),
            event=event,
            target_dir=worker_dir,
        )
        if mode == "pyswmm":
            return _benchmark_pyswmm(
                inp_path=prepared_inp_path,
                control_interval_sec=int(scenario.control_interval_sec),
                runtime_dir=worker_dir,
            )
        if mode == "gym":
            return _benchmark_swmm_gym(
                scenario=scenario,
                prepared_inp_path=prepared_inp_path,
                event=event,
            )
        raise ValueError(f"Unsupported benchmark mode: {mode!r}")
    finally:
        shutil.rmtree(worker_dir, ignore_errors=True)


def _summarize_batch(label: str, *, results: list[dict[str, float]], wall_elapsed_s: float) -> None:
    steps = [result["steps"] for result in results]
    elapsed = [result["elapsed_s"] for result in results]
    avg_ms = [result["avg_ms_per_step"] for result in results]
    print(
        f"{label} batch "
        f"workers={len(results)} "
        f"wall_elapsed_s={wall_elapsed_s:.3f} "
        f"mean_elapsed_s={sum(elapsed) / len(elapsed):.3f} "
        f"mean_steps={sum(steps) / len(steps):.1f} "
        f"mean_avg_ms_per_step={sum(avg_ms) / len(avg_ms):.2f} "
        f"min_avg_ms_per_step={min(avg_ms):.2f} "
        f"max_avg_ms_per_step={max(avg_ms):.2f}"
    )


def _run_parallel_batch(*, mode: str, event_id: str, parallel_workers: int) -> list[dict[str, float]]:
    """Run one benchmark mode in several independent worker processes."""
    mp_context = get_context("spawn")
    started_at = time.perf_counter()
    with ProcessPoolExecutor(
        max_workers=int(parallel_workers),
        mp_context=mp_context,
        initializer=_configure_single_thread_process,
    ) as executor:
        futures = [
            executor.submit(
                _run_single_benchmark,
                mode=mode,
                event_id=event_id,
            )
            for _ in range(int(parallel_workers))
        ]
        results = [future.result() for future in futures]
    wall_elapsed_s = time.perf_counter() - started_at
    _summarize_batch(
        "raw_pyswmm" if mode == "pyswmm" else "swmm_gym",
        results=results,
        wall_elapsed_s=wall_elapsed_s,
    )
    return results


def main() -> None:
    args = _parse_args()
    scenario, events = _event_lookup()
    if args.event_id not in events:
        known_ids = ", ".join(sorted(events)[:10])
        raise KeyError(f"Unknown event_id {args.event_id!r}. Example ids: {known_ids}")

    event = events[args.event_id]
    prepared_inp_path = _prepare_event_input(
        base_input_file=Path(scenario.base_input_file),
        event=event,
    )
    _print_event_summary(event, prepared_inp_path, int(scenario.control_interval_sec))

    if int(args.parallel_workers) > 1:
        print(f"parallel_workers: {int(args.parallel_workers)}")
        print("per-process thread clamp: 1")
        print()
        if args.mode in {"pyswmm", "both"}:
            _run_parallel_batch(
                mode="pyswmm",
                event_id=event.event_id,
                parallel_workers=int(args.parallel_workers),
            )
        if args.mode in {"gym", "both"}:
            _run_parallel_batch(
                mode="gym",
                event_id=event.event_id,
                parallel_workers=int(args.parallel_workers),
            )
        return

    for repeat_index in range(1, int(args.repeats) + 1):
        if args.mode in {"pyswmm", "both"}:
            _print_result(
                "raw_pyswmm",
                _benchmark_pyswmm(
                    inp_path=prepared_inp_path,
                    control_interval_sec=int(scenario.control_interval_sec),
                    runtime_dir=prepared_inp_path.parent,
                ),
                repeat_index,
            )
        if args.mode in {"gym", "both"}:
            _print_result(
                "swmm_gym",
                _benchmark_swmm_gym(
                    scenario=scenario,
                    prepared_inp_path=prepared_inp_path,
                    event=event,
                ),
                repeat_index,
            )


if __name__ == "__main__":
    main()
