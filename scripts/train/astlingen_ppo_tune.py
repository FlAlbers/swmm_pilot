"""Tune Astlingen PPO hyperparameters through the framework Tune happy path.

This companion script mirrors ``astlingen_ppo.py`` but runs one Ray Tune study
instead of one single training run. It keeps the public authoring surface at
the framework level:

1. build one base ``TrainingSpec`` from the Astlingen scenario
2. define one Ray-native Tune search space over framework field paths
3. run the generic ``TuneSpec`` entrypoint

The search-space values intentionally use Ray's own classes such as
``tune.choice(...)`` so the tuning surface stays familiar to Ray users while
still targeting framework-owned concepts like ``algorithm.learning_rate``.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (REPO_ROOT, REPO_ROOT / "src"):
    _path_str = str(_path)
    if _path_str not in sys.path:
        sys.path.insert(0, _path_str)

from scripts.smoke_tests._shared import print_result
from scripts.train.astlingen_ppo import (
    ACTION_DELTA_PENALTY_WEIGHT,
    ALGORITHM,
    CONTROL_INTERVAL_OVERRIDE_SEC,
    EVALUATION,
    EVENT_CATALOG,
    EXPERIMENT_ID,
    NUM_REMOTE_WORKERS,
    SHARED_ROOT,
    TRACKING,
    build_training_spec as build_base_training_spec,
)
from swmm_pilot.training import (
    RunConfig,
    TrackingConfig,
    TuneSpec,
    run_tune_entrypoint,
)


DEFAULT_STUDY_NAME = "Astlingen_PPO_Tune"
DEFAULT_TUNE_METRIC = "val/metric/cso_volume"
DEFAULT_TUNE_MODE = "min"
DEFAULT_NUM_SAMPLES = 8
DEFAULT_MAX_ENV_STEPS = 400_000


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment-id",
        default=EXPERIMENT_ID,
        help="Per-trial experiment id / MLflow experiment name.",
    )
    parser.add_argument(
        "--study-name",
        default=DEFAULT_STUDY_NAME,
        help="Tune study directory name under the shared runs root.",
    )
    parser.add_argument(
        "--preset",
        choices=("algo_compositions", "sampling_basics"),
        default="algo_compositions",
        help="Which built-in Ray Tune search space to run.",
    )
    parser.add_argument(
        "--metric",
        default=DEFAULT_TUNE_METRIC,
        help="Tune optimization metric.",
    )
    parser.add_argument(
        "--mode",
        choices=("min", "max"),
        default=DEFAULT_TUNE_MODE,
        help="Tune optimization mode.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=DEFAULT_NUM_SAMPLES,
        help="Ray Tune num_samples value for choice-based presets.",
    )
    parser.add_argument(
        "--training-iterations",
        type=int,
        default=40,
        help="Absolute training-iteration cap for every trial.",
    )
    parser.add_argument(
        "--max-env-steps",
        type=int,
        default=DEFAULT_MAX_ENV_STEPS,
        help="Lifetime sampled-env-step budget for every trial.",
    )
    parser.add_argument(
        "--num-remote-workers",
        type=int,
        default=NUM_REMOTE_WORKERS,
        help="Remote rollout workers for every trial.",
    )
    parser.add_argument(
        "--evaluation-num-env-runners",
        type=int,
        default=EVALUATION.num_env_runners,
        help="Evaluation env runners for every trial.",
    )
    parser.add_argument(
        "--tracking-uri",
        default=TRACKING.tracking_uri,
        help="Optional MLflow tracking URI override for every trial.",
    )
    return parser.parse_args()


def _build_search_space(preset: str):
    from ray import tune

    if preset == "algo_compositions":
        return {
            "algorithm.learning_rate": tune.choice([1e-4, 3e-4, 1e-3]),
            "algorithm.gamma": tune.choice([0.99, 0.995, 0.999]),
            "algorithm.network_hidden_layers": tune.choice(
                [
                    (64, 64),
                    (128, 128),
                    (256, 256),
                ]
            ),
        }
    if preset == "sampling_basics":
        return {
            "sampling.preserve_episodes": tune.choice([True, False]),
            "sampling.fragment_length": tune.choice([16, 32, 64]),
            "algorithm.train_batch_size_per_learner": tune.choice([8192, 16384]),
        }
    raise ValueError(f"Unknown tune preset: {preset!r}")


def main() -> None:
    args = _parse_args()
    search_space = _build_search_space(args.preset)
    base_training_spec = build_base_training_spec(
        training_iterations=args.training_iterations,
        tracking_uri=args.tracking_uri,
        num_remote_workers=args.num_remote_workers,
        evaluation_num_env_runners=args.evaluation_num_env_runners,
    )
    tune_run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tune_base_run_id = f"ppo_tune_{args.preset}_{tune_run_timestamp}"
    base_training_spec = replace(
        base_training_spec,
        run=replace(
            base_training_spec.run,
            experiment_id=str(args.experiment_id),
            run_id=tune_base_run_id,
            output_root=SHARED_ROOT / "runs",
        ),
        tracking=TrackingConfig(
            tracking_uri=args.tracking_uri,
            tracking_experiment=str(args.experiment_id),
        ),
        max_env_steps=int(args.max_env_steps),
        metadata={
            **dict(base_training_spec.metadata or {}),
            "tune_preset": args.preset,
        },
    )
    tune_spec = TuneSpec(
        base=base_training_spec,
        name=str(args.study_name),
        metric=str(args.metric),
        mode=str(args.mode),
        num_samples=int(args.num_samples),
        search_space=search_space,
    )
    results = run_tune_entrypoint(
        tune_spec,
        preview_label=str(args.study_name),
        preview_extra={
            "shared_root": str(SHARED_ROOT),
            "event_catalog_path": str((SHARED_ROOT / EVENT_CATALOG.catalog_path).resolve()),
            "event_years": EVENT_CATALOG.years,
            "sample_count": EVENT_CATALOG.sample_count,
            "validation_split_fraction": EVENT_CATALOG.validation_split_fraction,
            "control_interval_sec": CONTROL_INTERVAL_OVERRIDE_SEC,
            "base_learning_rate": ALGORITHM.learning_rate,
            "base_gamma": ALGORITHM.gamma,
            "base_network_hidden_layers": tuple(ALGORITHM.network_hidden_layers),
            "action_delta_penalty_weight": ACTION_DELTA_PENALTY_WEIGHT,
        },
    )
    best_result = results.get_best_result(metric=str(args.metric), mode=str(args.mode))
    print_result(
        "Astlingen_PPO_Tune",
        study_name=str(args.study_name),
        experiment_id=str(args.experiment_id),
        trial_count=len(results),
        best_metric=args.metric,
        best_mode=args.mode,
        best_metric_value=best_result.metrics.get(str(args.metric)),
        best_trial_path=getattr(best_result, "path", None),
        output_root=str(SHARED_ROOT / "runs"),
    )


if __name__ == "__main__":
    main()
