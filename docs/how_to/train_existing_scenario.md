# Train an Existing Scenario

Train one of the bundled scenarios (Astlingen or Bellinge) and change single
elements of it for an experiment. The simplest start is to copy a script from
`scripts/train/`; the [Astlingen PPO Example](../start/astlingen_ppo_example.md)
lists them. This page shows the pieces those scripts are made of.

## Minimal training script

```python
from pathlib import Path

from swmm_pilot.scenario_tools import CatalogEventSelection, prepare_catalog_events
from swmm_pilot.scenarios.astlingen import (
    ASTLINGEN_EVENT_CATALOG_RELATIVE_PATH,
    build_astlingen_scenario,
    resolve_astlingen_runtime_input,
)
from swmm_pilot.training import (
    DistributedTopology, EvaluationConfig, PpoConfig, RunConfig, TrainingSpec,
    run_training_entrypoint,
)

shared_root = Path(".").resolve()           # repository root: data/ and runs/ live here

# Downloads the Astlingen model on first use and writes a copy without its
# embedded control rules to runs/_generated_inputs/.
base_input_file = resolve_astlingen_runtime_input(shared_root=shared_root)

train_events, eval_events, event_metadata = prepare_catalog_events(
    shared_root=shared_root,
    selection=CatalogEventSelection(
        catalog_path=ASTLINGEN_EVENT_CATALOG_RELATIVE_PATH,
        years=(2000,),
        min_avg_depth_mm=5.0,
        validation_split_fraction=0.1,
        event_split_seed=42,
    ),
    base_input_file=base_input_file,
)

scenario = build_astlingen_scenario(
    shared_root=shared_root,
    base_input_file=base_input_file,
    train_events=train_events,
    eval_events=eval_events,
    control_interval_sec=300,
    metadata=event_metadata,               # recorded in the run manifest
)

spec = TrainingSpec(
    scenario=scenario,
    run=RunConfig(experiment_id="Astlingen_PPO", run_id="my_first_run",
                  output_root=shared_root / "runs"),
    algorithm=PpoConfig(learning_rate=1e-4, gamma=0.995),
    topology=DistributedTopology.remote_only(4),
    evaluation=EvaluationConfig(interval=5),
    training_iterations=20,
)
run_training_entrypoint(spec)
```

`shared_root` is the directory that holds `data/` and `runs/`. Scripts read it
from `SWMM_PILOT_SHARED_ROOT` so a cluster job can point it at shared storage.

## TrainingSpec settings

| Field | Object | Typical change |
| --- | --- | --- |
| `algorithm` | `PpoConfig`, `SacConfig`, or `RllibAlgorithmConfig` | learning rate, discount, network size |
| `topology` | `DistributedTopology.remote_only(n)` / `.local_only()` | parallel SWMM workers; one CPU core each |
| `evaluation` | `EvaluationConfig(interval=…)` | validation frequency; `interval=0` disables it |
| `sampling` | `SamplingConfig` | `preserve_episodes=True` samples whole events; `sample_timeout_s` for slow models |
| `checkpointing` | `CheckpointConfig(frequency=5, num_to_keep=3)` | how many checkpoints to keep |
| `episode_artifacts` | `EpisodeArtifactConfig` | per-step logs and SWMM files: `"none"`, `"summary"`, or `"full"` for train and eval |
| `tracking` | `TrackingConfig(tracking_uri=…)` | MLflow; needs the `tracking` extra |
| `rllib` | `RllibBackendConfig(algo_config={…})` | raw RLlib keys; see [Training Overrides](../advanced/training_overrides.md) |
| `training_iterations`, `max_env_steps`, `max_wall_time_s` | — | stop criteria; whichever is reached first |
| `seed` | — | passed to RLlib as `seed` unless `rllib.algo_config` sets one |

## Change one element for an experiment

The scenario builders accept overrides, so an experiment can change one element
without editing `src/swmm_pilot/scenarios/`. Only move a change into the
scenario module when it becomes the new default for the task.

**Reward**:

```python
from swmm_pilot.scenarios.astlingen import build_astlingen_floodpen_reward

scenario = build_astlingen_scenario(
    ...,
    metric_reward=build_astlingen_floodpen_reward(
        reward_scale=1000.0, cso_weight=1.0, flood_weight=2.0, action_delta_weight=0.001,
    ),
)
```

When `metric_reward` is given, the builder's own `reward_scale` argument is not
used.

**Observations**: start from the default and remove or add signals:

```python
from swmm_pilot import signal
from swmm_pilot.scenario_tools import compose_observation_spec
from swmm_pilot.scenarios.astlingen import build_astlingen_training_observation_spec

observation_spec = compose_observation_spec(
    build_astlingen_training_observation_spec(),
    exclude_prefixes=("raingage.RG3", "raingage.RG4"),   # matches the signal's string form
    include=(signal.system().episode_elapsed_fraction,),
)
scenario = build_astlingen_scenario(..., observation_spec=observation_spec)
```

`compose_observation_spec` does not remove duplicates, so don't re-add signals
that are already in the base list.

**Controls**: pass a subset or different settings with
`control_specs=[control.orifice("V2").discrete(0.1075, 0.2366, 1.0), ...]`.

**Metrics**: pass `metrics=[...]`. Without a metric named `cso_volume`, the
default reward cannot be built, so pass `metric_reward` as well.

**Control interval**: `control_interval_sec=300`.

## Bellinge

`build_bellinge_scenario` and `scripts/train/bellinge_ppo_example.py` work the
same way, but the Bellinge model is not downloaded automatically. Place
`BellingeSWMM_v021_nopervious.inp` and its rainfall file in `data/Bellinge/`.
The paper-reproduction tools can fetch them from the
[DTU dataset](https://doi.org/10.11583/DTU.12513428.v2):

```bash
python -m experiments.paper.assets bellinge --download-bellinge data/Bellinge
python -m scripts.event_catalogs.generate_belling_event_catalog --years 2009
```

The second command writes `data/Bellinge/bellinge_event_catalog.json`, which
the example selects its 2009 events from.
