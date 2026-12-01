# Create a Scenario

Set up your own SWMM network as a reusable scenario module and train it.
[Define Signals and Controls](define_signals_and_controls.md) lists everything
the builders used below can do.

## 1. Prepare the SWMM model

- Keep the `.inp` and the files it references (rainfall `.dat`/`.txt`, hotstart)
  together. SWMM-Pilot copies a working input per event and resolves relative
  file references from the model's directory.
- Remove the `[CONTROLS]` rules that act on the assets the agent will control,
  or SWMM will keep applying them. Keep a copy of the original for rule-based
  baselines.
- Make sure the rainfall time series covers the periods you want to simulate.
  Each event overrides `START_DATE`, `END_DATE`, and the report times; the rest
  of `[OPTIONS]` is used as is.

## 2. Write the scenario module

Put the task definition in one module, for example
`src/swmm_pilot/scenarios/my_network.py`, so every training script uses the same
observations, controls, metrics, and reward:

```python
from pathlib import Path

from swmm_pilot import control, reward, signal
from swmm_pilot.scenario_tools import Scenario

MY_INPUT = Path("data/my_network/model.inp")

OBSERVATION_SPEC = [
    signal.node("T1").depth.normalized(scale=4.0, clip=(0.0, 2.0)),
    signal.link("V1").current_setting,
    signal.raingage("RG1").rainfall_past(30).normalized(scale=20.0),
    signal.system().time_sin,
]
CONTROL_SPECS = [control.orifice("V1").discrete(0.0, 0.5, 1.0)]
METRICS = [
    signal.volume_from_cumulative(
        "overflow_volume", [signal.node("T1").flooding_volume],
    ).track_as_metric(),
]


def build_my_scenario(*, train_events, eval_events=(), control_interval_sec=300,
                      metric_reward=None, **overrides):
    return Scenario(
        inp_path=MY_INPUT.resolve(),
        observation_spec=overrides.pop("observation_spec", OBSERVATION_SPEC),
        control_specs=overrides.pop("control_specs", CONTROL_SPECS),
        metrics=overrides.pop("metrics", METRICS),
        metric_reward=metric_reward
        or reward.weighted_step_penalty(overflow_volume=1.0, scale=1000.0),
        train_events=train_events,
        eval_events=eval_events,
        control_interval_sec=control_interval_sec,
        **overrides,
    )
```

The keyword arguments let a training script change one element for one
experiment without editing the module. `build_astlingen_scenario` in
`src/swmm_pilot/scenarios/astlingen.py` is a full example of this pattern.

## 3. Choose events

Events are passed to the scenario, not stored in it, so the same scenario can be
trained on different event sets.

**Manual events**: list the periods yourself.

```python
from swmm_pilot.scenario_tools import ScenarioEvent, build_event_specs_from_events

def events(prefix, periods):
    return build_event_specs_from_events(
        [ScenarioEvent(start=s, end=e) for s, e in periods],
        prefix=prefix, base_input_file=MY_INPUT.resolve(),
        lead_hours=6, tail_hours=12,   # simulated before and after each period
    )

train_events = events("train", [("2020-06-01T10:00", "2020-06-01T16:00"),
                                ("2020-08-14T02:00", "2020-08-14T09:00")])
eval_events = events("eval", [("2020-07-12T08:00", "2020-07-12T14:00")])
```

**Event catalog**: build a catalog from the rainfall record once, then select
events by year, depth, or intensity with a fixed seed. See
[Use Event Catalogs](use_event_catalogs.md).

Validation (`eval_events`) is optional but needed for checkpoint selection.
Keep any held-out test events out of both lists.

## 4. Train it

```python
from swmm_pilot.training import (
    DistributedTopology, EvaluationConfig, PpoConfig, RunConfig, TrainingSpec,
    run_training_entrypoint,
)

spec = TrainingSpec(
    scenario=build_my_scenario(train_events=train_events, eval_events=eval_events),
    run=RunConfig(experiment_id="MyNetwork_PPO", run_id="baseline_obs",
                  output_root=Path("runs").resolve()),   # must be absolute
    algorithm=PpoConfig(learning_rate=5e-5, gamma=0.995),
    topology=DistributedTopology.remote_only(4),            # 4 parallel SWMM workers
    evaluation=EvaluationConfig(interval=5),                # validate every 5 iterations
    training_iterations=50,
)
run_training_entrypoint(spec)
```

Start with `DistributedTopology.local_only()` while debugging; it runs one SWMM
simulation in the driver process. [Train an Existing Scenario](train_existing_scenario.md)
covers the remaining `TrainingSpec` settings.

Start small: a few observations near the controlled assets, one or two
actuators, and one metric in the reward. Extend once the first run behaves as
expected.
