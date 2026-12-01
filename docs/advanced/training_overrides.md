# Training Overrides

`PpoConfig`, `SacConfig`, and the other `TrainingSpec` fields cover the usual
settings. For anything else, `TrainingSpec.rllib` passes raw RLlib
configuration through. Prefer the curated fields where they exist. They are
recorded in the run manifest under stable names.

## `RllibBackendConfig`

```python
from swmm_pilot.training import RllibBackendConfig, TrainingSpec

spec = TrainingSpec(
    ...,
    rllib=RllibBackendConfig(
        algo_config={"lambda": 0.97, "clip_param": 0.1},    # RLlib config-dict keys
        env_runner={"num_envs_per_env_runner": 1},          # AlgorithmConfig.env_runners(...) keys
    ),
)
```

| Field | Effect |
| --- | --- |
| `algo_config` | raw keys, applied last with `AlgorithmConfig.update_from_dict` |
| `env_runner` | raw env-runner keys; these override SWMM-Pilot's sampling defaults, including `SamplingConfig` |
| `multi_agent_config` | raw multi-agent settings (policies, mapping) |
| `callbacks_class` | your own `RLlibCallback` subclass |
| `tune` | merged into the Ray Tune `param_space`, not into `TuneConfig` |
| `env_name` | registered environment name; default `"swmm_gym"` |
| `cap_complete_episode_workers` | with `SamplingConfig(preserve_episodes=True)`, reduce the worker count so whole episodes fit the batch; default `True` |
| `mode` | `"merge"` (default) or `"native"`, see below |

## Which value wins

- Curated fields override raw `algo_config` keys:
  - PPO: `learning_rate` and `gamma` replace `lr` and `gamma`.
  - SAC: `gamma`, `actor_learning_rate`, `critic_learning_rate`, `tau`,
    `training_intensity`, `num_steps_sampled_before_learning_starts`, and
    `replay_buffer_capacity` replace their raw counterparts.

  Leave a curated field at `None` to control the value through `algo_config`.
- `env_runner` keys override `SamplingConfig` values.
- `TrainingSpec(seed=…)` is used only if `algo_config` has no `seed`. The value
  actually used is recorded in the run metadata. A fixed seed does not give
  identical results across machines.
- With `RllibAlgorithmConfig`, its `config` overrides `rllib.algo_config`.

## Native mode

`PpoConfig` and `SacConfig` always use `mode="merge"`; any other mode raises an
error. To configure an RLlib algorithm entirely yourself, use
`RllibAlgorithmConfig` with `mode="native"`:

```python
from swmm_pilot.training import RllibAlgorithmConfig, RllibBackendConfig

spec = TrainingSpec(
    ...,
    algorithm=RllibAlgorithmConfig(algorithm_name="PPO", config={"lr": 3e-4, "num_epochs": 3}),
    rllib=RllibBackendConfig(mode="native"),
)
```

SWMM-Pilot still wires the environment, events, evaluation, and outputs. The
algorithm-side configuration is yours.

In raw configs (`RllibAlgorithmConfig.config` or `RllibBackendConfig.algo_config`),
put network settings under `"_model_config"`, for example
`{"_model_config": {"fcnet_hiddens": [128, 128], "fcnet_activation": "tanh"}}`.
RLlib's current API stack ignores the legacy `"model"` key without an error.
Check the effective network with `config.model_config` on the built RLlib
config, as `notebooks/Tutorials/01_Native_RLlib_Configuration.ipynb` does.

## SAC networks

`SacConfig.actor_hidden_layers`, `critic_hidden_layers`,
`actor_hidden_activation`, and `critic_hidden_activation` set RLlib's
`fcnet_hiddens` and `fcnet_activation`. The default RLlib SAC module shares
these encoder settings, so actor and critic values must match; the networks
still have separate weights. Continuous-action critics also use RLlib's action
encoder and fusion network. Asymmetric architectures need a custom RLModule
through `RllibAlgorithmConfig`. If you override `model_config` or
`rl_module_spec` directly, check the resolved module in a checkpoint rather than
relying on the curated fields.
