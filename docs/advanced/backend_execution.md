# Execution Paths

SWMM-Pilot runs a scenario in one of two ways. Both use the same `Scenario`,
events, and `SwmmGym`. They differ in what drives the environment.

| | Training | Simulation without training |
| --- | --- | --- |
| Entry point | `TrainingSpec` → `run_training_entrypoint(spec)` | `RunSpec` → `RunOrchestrator().run(spec, ...)` |
| Drives the env | RLlib rollout workers, through Ray Tune | the direct executor: a fixed policy, one or more local processes |
| Use for | PPO, SAC, any RLlib algorithm | rule-based baselines, evaluating a trained checkpoint, smoke tests |
| Writes | Tune trial directory with checkpoints, metrics, and episode files | per-event episode logs and an aggregate summary |

## Training path

```text
TrainingSpec
  -> compile_training_spec()     picks the PPO, SAC, or generic RLlib compiler
  -> RLlib AlgorithmConfig + Ray Tune Tuner
  -> rollout workers, each owning a partition of the training events
```

`compile_training_spec(spec)` returns the backend-specific runtime spec without
starting Ray, and `print_training_preview(spec)` prints a summary of it. Both are
useful for checking a configuration before training. Raw RLlib settings go
through `TrainingSpec.rllib`; see [Training Overrides](training_overrides.md).

## Simulation path

```python
from swmm_pilot.orchestration import RunOrchestrator, RunSpec, SchedulerContext

env_config = scenario.build_env_config()      # the same env the agent trains on
spec = RunSpec(
    experiment_id="MyNetwork_eval",
    events=scenario.eval_events,
    env_config=env_config,
    backend="direct_executor",
    backend_config={
        "output_root": "runs/evaluation",
        "policy": my_policy,             # "sample", "zero", or a callable
        "num_workers": 4,
        "mode": "multiprocess",          # or "single"
    },
)
result = RunOrchestrator().run(spec, SchedulerContext.local_default(), run_id="eval_1")
```

A callable policy has the signature `policy(env, observation, info, step) -> action`.
For a rule-based baseline, keep the model's `[CONTROLS]` rules and pass empty
`control_specs` in `env_config`; SWMM then controls the assets itself.
`experiments/paper/execution.py` shows both a baseline and a checkpoint policy
that loads an RLlib `RLModule`.

`RunOrchestrator` also accepts `backend="rllib"`, but that path builds PPO only.
Use `TrainingSpec` for training.

## Where changes belong

- Task definition: observations, controls, metrics, reward → scenario module
- Experiment choices: events, hyperparameters, workers → training script and `TrainingSpec`
- Translation to RLlib or Tune → `swmm_pilot.training` compilers
- Environment behavior → `swmm_pilot.env`

`Scenario`, `CatalogEventSelection`, `TrainingSpec` and its config objects, and
the `signal`/`control`/`reward` builders are the stable surface. Compiler
internals, Tune launch details, and `RllibBackendConfig` shapes may change
between versions.
