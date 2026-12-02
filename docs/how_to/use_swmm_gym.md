# Use SwmmGym Directly

`SwmmGym` (`swmm_pilot.env.SwmmGym`) is the Gymnasium environment behind every
training run. You can use it on its own: with your own agent or another RL
library, for rule testing, or to check a scenario before training. It is also
registered as `gymnasium.make("SwmmGym-v0", ...)` once `swmm_pilot.env` has
been imported.

```python
from swmm_pilot import control, reward, signal
from swmm_pilot.env import SwmmGym

env = SwmmGym(
    inp_path="model.inp",
    observation_spec=[signal.node("T1").depth, signal.link("V2").current_setting],
    control_specs=[control.orifice("V2").discrete(0.1075, 0.2366, 1.0)],
    control_interval_sec=300,
    metrics=[signal.volume_from_cumulative(
        "overflow_volume", [signal.node("T1").flooding_volume]).track_as_metric()],
    metric_reward=reward.weighted_step_penalty(overflow_volume=1.0, scale=1000.0),
    episode_artifact_mode="none",
)
obs, info = env.reset()
terminated = truncated = False
while not (terminated or truncated):
    obs, reward_value, terminated, truncated, info = env.step(env.action_space.sample())
env.close()
```

`Scenario.build_env_config()` returns these keyword arguments for a scenario,
so `SwmmGym(**scenario.build_env_config())` gives you the scenario's
environment. It simulates the model's own time period; the training runtime
adds each worker's events as an `event_map` (see [Events](#events)).

Only one SWMM simulation can be open per Python process. Parallel rollouts
therefore use one process per environment, which is what RLlib's workers do.

## Episode lifecycle

- `reset()` picks the next event, writes a working `.inp` with the event's time
  window, opens a fresh SWMM simulation, and returns the first observation.
- `step(action)` decodes the action, sets the actuators, advances SWMM by
  `control_interval_sec`, updates metrics and reward, and returns
  `(obs, reward, terminated, truncated, info)`. `terminated` is set when the
  simulation ends; `truncated` when `max_steps` is reached.
- `close()` closes the simulation and writes any pending episode files.

## Constructor arguments

| Group | Arguments |
| --- | --- |
| Model and events | `inp_path`, `hotstart_path`, `event_map`, `event_order`, `max_steps` |
| Observations | `observation_spec`, `include_prev_action` |
| Actions | `control_specs`, `control_interval_sec`, `action_encoding` (`"per_target"` or `"joint_discrete"`), `discrete_steps` |
| Metrics and reward | `metrics`, `metric_reward`, `reward_fn`, `reward_signal_refs`, `cso_node_ids` |
| Diagnostics | `step_info_signal_refs`, `episode_summary_signal_refs`, `compute_legacy_diagnostics`, `profile_step_timing` |
| Episode files | `log_dir`, `log_spec`, `episode_artifact_mode` (`"none"`, `"summary"`, `"full"`), `full_artifacts_every_n_episodes`, `auto_configure_swmm_reporting`, `report_targets` |
| Forecasts | `precip_forecast` (`"inp_perfect"` or a CSV config) |
| Set by the runtime | `worker_index`, `env_index`, `runtime_phase`, `progress_status_dir`, `progress_heartbeat_interval_s` |

The constructor docstring describes each argument.

## Events

Without `event_map`, every episode simulates `inp_path` as is. With it, episodes
cycle through the events in `event_order` (or insertion order):

```python
event_map = {
    "e1": {
        "inp_path": "model.inp",            # optional, defaults to inp_path
        "input_overrides": {"options": {
            "START_DATE": "08/10/2000", "START_TIME": "21:00:00",
            "END_DATE": "08/11/2000", "END_TIME": "21:00:00",
        }},
        "hotstart_path": None,              # optional
        "forecast_path": None,              # optional, for precip_forecast="csv"
    },
}
```

The training runtime builds these maps from the scenario's `EventSpec`s and
gives each worker its own share.

## Observations and actions

The observation is a flat `float32` vector, one entry per signal in
`observation_spec`, with any `.normalized(...)` transform applied. The action
space follows from `control_specs`:

- one `Discrete` per discrete or binary control (combined as `MultiDiscrete`)
- `Box` for continuous controls
- one `Discrete` over all combinations with `action_encoding="joint_discrete"`

Actions are decoded to physical settings before they are applied. The
per-step log and the reward payload hold both the raw and the decoded action.

## Metrics and rewards

- `metrics`: composed signals evaluated every control step. Only metrics wrapped
  in `.track_as_metric()` appear in `info["metrics"]` (per step) and
  `info["episode_metrics"]` (running episode totals).
- `metric_reward`: a `reward.weighted_step_penalty(...)` over those metric
  names, optionally with `action_delta_weight`.
- `reward_fn`: a callable for anything else. It receives a payload dict and
  returns a `float` or `(reward, extras)`; `extras` are merged into `info`. The
  payload includes the live node and link handles, step count, observation,
  raw, decoded, and previous action, metric values, and any `reward_signal_refs`.

`metric_reward` and `reward_fn` are mutually exclusive.

## Multi-agent

`SwmmMultiAgentGym` (`"SwmmMultiAgentGym-v0"`) runs one SWMM simulation shared
by several agents. Each `AgentSpec` has its own observation spec, control specs,
and optional `agent_reward_fn`. A `shared_reward_fn` or `metric_reward` gives
all agents a common reward. `scripts/train/astlingen_multi_agent_ppo.py` is a
complete example.
