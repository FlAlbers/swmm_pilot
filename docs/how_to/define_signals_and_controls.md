# Define Signals and Controls

What the agent observes (signals) and what it can change (controls) are built
with three builders:

```python
from swmm_pilot import control, reward, signal
```

The builders only describe SWMM quantities; nothing touches SWMM until
`SwmmGym` loads the model and resolves them.

## Observation signals

An observation spec is a list of signals. Each entry becomes one feature in the
order given.

```python
observation_spec = [
    signal.node("T1").depth.normalized(scale=5.0, clip=(0.0, 2.0)),
    signal.node("J8").depth.normalized(scale=3.0),
    signal.link("V2").current_setting,
    signal.raingage("RG1").rainfall_past(15).normalized(scale=20.0),
    signal.system().time_sin,
    signal.system().episode_elapsed_fraction,
]
```

`.normalized(scale=, center=0.0, clip=None)` applies `(x - center) / scale` and
then optional clipping. Use it to bring depths and rainfall totals to similar
magnitudes.

| Builder | Attributes |
| --- | --- |
| `signal.node(id)` | `depth`, `head`, `volume`, `flooding`, `flooding_volume`, `total_inflow`, `total_outflow`, `pollut_quality(p)`, `inflow_quality(p)`, `reactor_quality(p)` |
| `signal.link(id)` | `flow`, `depth`, `volume`, `froude`, `current_setting`, `target_setting`, `pollut_quality(p)`, `total_loading(p)`, `pollut_rate(p)`, `reactor_quality(p)` |
| `signal.link(id)` for pumps | `pump_flow`, `pump_current_setting`, `pump_target_setting`, `pump_head_gain`, `pump_hydraulic_power` |
| `signal.raingage(id)` | `rainfall`, `rainfall_past(minutes)` |
| `signal.system()` | `rainfall`, `rainfall_cumulative`, `rainfall_past(minutes)`, `rainfall_forecast(minutes)`, `runoff`, `evaporation`, `infiltration`, `flood_vol_total`, `flood_rate_total`, `routing_stats(key)`, `runoff_stats(key)`, `time_sin`, `time_cos`, `episode_elapsed_fraction` |

`(p)` takes a pollutant name, such as `pollut_quality("TSS")`.

A good first observation holds the states near the controlled assets, the
current actuator settings, recent rainfall, and a time feature. Widen it once a
first run works.

## Metrics

A metric aggregates one or more signals over each control step and episode.
Rewards, validation results, and checkpoint selection are all based on metrics.

```python
cso_volume = signal.compose(
    name="cso_volume",
    signals=[signal.node(n).flooding_volume for n in ("T1", "T2", "CSO7")],
    input_temporal="cumulative",   # the SWMM value is a running total
    time_transform="delta",        # take the increase over the control step
    aggregation="sum",             # sum over the listed nodes
    negative_handling="clamp_zero",
    unit="m3",
).track_as_metric()                # report it per episode (sum by default)
```

| `input_temporal` + `time_transform` | Use for | Shortcut |
| --- | --- | --- |
| `"cumulative"` + `"delta"` | running totals such as `flooding_volume` | `signal.volume_from_cumulative(name, sources)` |
| `"rate"` + `"integral"` | flows in m³/s, integrated to m³ per step | `signal.volume_from_rate(name, sources)` |
| `"instantaneous"` + `"current"` | states such as depth or setting at the end of the step | `signal.current_value(name, sources)` |

Only metrics wrapped in `.track_as_metric()` appear in `info["metrics"]`,
training results, and reports. The shortcuts return a composed signal, so call
`.track_as_metric()` on them as well.

## Reward

The usual reward is a weighted, negative sum of tracked metrics per control step:

```python
metric_reward = reward.weighted_step_penalty(
    cso_volume=1.0,            # weight per metric name
    scale=1000.0,              # divide the penalty by this
    action_delta_weight=0.0,   # optional penalty on changes in actuator settings
)
```

Pass it as `Scenario(metric_reward=...)`. A custom callable can be passed as
`reward_fn` instead; see [SwmmGym](../advanced/swmm_gym.md#metrics-and-rewards). Setting
both raises an error.

## Controls

A control spec names one actuator and its admissible settings:

```python
control_specs = [
    control.orifice("V2").discrete(0.1075, 0.2366, 1.0),
    control.pump("P1").binary(),               # 0.0 or 1.0
    control.weir("W1").continuous(0.0, 1.0),
]
```

| Asset builders | Action modes |
| --- | --- |
| `control.orifice`, `control.pump`, `control.weir`, `control.outlet`, `control.conduit` | `discrete(*values)`, `discrete_from(values)`, `binary(low=0.0, high=1.0)`, `continuous(low, high)` |

All modes set the SWMM link `setting`. With several discrete controls the
default action space is one choice per actuator (multi-discrete). Algorithms
that need a single choice, such as RLlib's discrete SAC, can use
`env_options={"action_encoding": "joint_discrete"}` to enumerate all
combinations instead.

Remove `[CONTROLS]` rules in the `.inp` that act on the agent's assets.
SWMM keeps evaluating them during the simulation, so they can override the
agent's settings.

## Next

- [Create a Scenario](create_a_scenario.md): put these into a `Scenario`
- [SwmmGym](../advanced/swmm_gym.md): how signals, metrics, and rewards behave inside the environment
