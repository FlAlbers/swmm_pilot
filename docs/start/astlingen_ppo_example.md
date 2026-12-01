# Astlingen PPO Example

[`scripts/train/astlingen_ppo_example.py`](https://github.com/FlAlbers/swmm_pilot/blob/main/scripts/train/astlingen_ppo_example.py)
is the script from the [Quickstart](quickstart.md) and the template for your own
training scripts. Its settings are module-level constants, numbered in the order
you would normally change them:

| Section | Sets | Framework object |
| --- | --- | --- |
| 1. Output root | where `runs/` lives (`SWMM_PILOT_SHARED_ROOT`) | — |
| 2. Run identity | experiment and run names in the file system and MLflow | `RunConfig` |
| 3–4. Event source and selection | which catalog events become training and validation episodes | `CatalogEventSelection` |
| 5. Control interval | seconds between agent decisions (300 s instead of the scenario's 60 s) | `Scenario.control_interval_sec` |
| 6. Reward | reward scale and action-change penalty | `metric_reward` |
| 7. PPO settings | iterations, rollout workers, learning rate, network | `PpoConfig`, `DistributedTopology` |
| 8–9. Validation and checkpoints | validation every 5 iterations, keep the last 3 checkpoints | `EvaluationConfig`, `CheckpointConfig` |
| 10. Episode files | which episodes write per-step logs and SWMM outputs | `EpisodeArtifactConfig` |
| 11. Tracking | MLflow URI (`MLFLOW_TRACKING_URI` overrides it) | `TrackingConfig` |

Below the constants, the `CUSTOM_*_METRIC` definitions show how a script can
replace the scenario's metrics with its own `signal.compose(...)` metrics.
`build_training_spec()` then:

1. resolves the Astlingen input (downloading it on first use),
2. selects the events,
3. calls `build_astlingen_scenario(...)` with the overrides above,
4. returns a `TrainingSpec`.

`main()` passes that spec to `run_training_entrypoint(...)` and writes the
post-training report.

## What belongs in the script

The script holds what changes between experiments: events, names,
hyperparameters, reward shaping, and tracking. Defaults that define the task
stay in [`src/swmm_pilot/scenarios/astlingen.py`](https://github.com/FlAlbers/swmm_pilot/blob/main/src/swmm_pilot/scenarios/astlingen.py):
observations, controls, metrics, the default reward, and the `Scenario` builder.
[Framework Model](../concepts/framework_model.md) explains the split.

For a new experiment, copy the script and change only the constants that differ.

## Other bundled scripts

| Script | Difference from this example |
| --- | --- |
| `astlingen_sac_example` | SAC instead of PPO |
| `astlingen_ppo_floodpen_example`, `astlingen_sac_floodpen_example` | adds a penalty for flooding outside the CSO nodes |
| `astlingen_multi_agent_ppo` | one PPO policy per actuator (`SwmmMultiAgentGym`) |
| `astlingen_ppo` | cluster-sized variant: 80 workers, more events, `--num-remote-workers` and `--tracking-uri` flags |
| `astlingen_ppo_tune` | Ray Tune hyperparameter search around `astlingen_ppo` |
| `bellinge_ppo_example` | Bellinge network; needs the Bellinge data in `data/Bellinge/` (see [Train an Existing Scenario](../how_to/train_existing_scenario.md#bellinge)) |
| `astlingen_baseline_bc`, `astlingen_baseline_bc_floodpen` | simulate the rule-based baseline controls; no training |

The training scripts accept `--training-iterations`, `--run-id`, and `--resume` (see `--help`).
