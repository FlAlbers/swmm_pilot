<p align="center">
  <img src="notebooks/Tutorials/images/SWMM_PILOT_LOGO.png" alt="SWMM-Pilot logo" width="220">
</p>

# SWMM-Pilot

SWMM-Pilot (`swmm_pilot`) is a configurable experiment framework for
reinforcement learning (RL) in urban drainage control. It couples the Storm
Water Management Model (SWMM) through [PySWMM](https://github.com/pyswmm/pyswmm)
to [RLlib/Ray](https://docs.ray.io/en/latest/rllib/) and adds what a study needs
around the simulator–agent loop: rainfall-event management, coordinated
training and validation, checkpoint selection, and traceable run records.

SWMM-Pilot is built around three objects:

- **`Scenario`**: the drainage-control problem. It holds the SWMM model,
  rainfall events, observation signals, controllable assets, metrics, and reward.
- **`TrainingSpec`**: how to learn it. It holds the algorithm (PPO, SAC, or any
  RLlib algorithm), workers, validation schedule, checkpointing, tracking, and
  outputs.
- **`SwmmGym`**: the Gymnasium environment that steps SWMM through PySWMM.
  Every training run uses it, and you can also use it on its own with your own
  agent, a rule-based controller, or any Gymnasium-compatible RL library.

SWMM-Pilot compiles a `Scenario` and a `TrainingSpec` into an RLlib run, in
which each rollout worker steps its own `SwmmGym`. It writes a run manifest,
event assignments, metrics, checkpoints, and per-episode SWMM outputs. MLflow
tracking is optional.

<p align="center">
  <img src="docs/figures/framework_architecture_compact.png" alt="SWMM-Pilot architecture: Scenario and TrainingSpec feed the experiment orchestration, which configures RLlib/Ray and the SwmmGym environment runtime around PySWMM/SWMM and collects the experiment outputs" width="900">
</p>

## Install

Python 3.12 is the tested version. From a clone of this repository:

```bash
python -m pip install -e ".[training]"
```

| Extra | Adds |
| --- | --- |
| *(none)* | `SwmmGym` environment only (gymnasium, PySWMM) |
| `training` | RLlib/Ray, PyTorch, pandas, matplotlib. Needed for everything below |
| `tracking` | MLflow. Without it, tracking settings are silently ignored |
| `notebooks` | Jupyter for the tutorials in `notebooks/Tutorials/` |
| `webui` | Browser-based run inspection ([needs a frontend build](docs/how_to/inspect_results_with_viewer.md)) |
| `dev`, `docs` | pytest, Sphinx |
| `all` | Everything above |

No GPU is needed. Training runs on CPU, and each parallel rollout worker is one
SWMM process. Conda users can create a full environment with
`conda env create -f swmm_pilot_env.yml`.

## First run

```bash
python -m scripts.train.astlingen_ppo_example --training-iterations 10
```

This trains PPO on the Astlingen benchmark. The first run downloads the
Astlingen SWMM model from GitHub, so it needs internet access. The script uses
10 rollout workers, so allow about 12 CPU cores, or lower `NUM_REMOTE_WORKERS`
in the script. Results are written to `runs/Astlingen_PPO/<trial>/`. The
[Quickstart](docs/start/quickstart.md) explains what to look at next.

With the `tracking` extra, each run is also logged to MLflow, including the
training and validation metrics:

<p align="center">
  <img src="notebooks/Tutorials/images/mlflow_run_metrics.jpg" alt="Validation metrics of an Astlingen PPO run in the MLflow UI" width="800">
</p>

## Your own network, in short

```python
from pathlib import Path
from swmm_pilot import control, reward, signal
from swmm_pilot.scenario_tools import Scenario, ScenarioEvent, build_event_specs_from_events
from swmm_pilot.training import (
    DistributedTopology, PpoConfig, RunConfig, TrainingSpec, run_training_entrypoint,
)

inp = Path("my_network.inp")  # remove [CONTROLS] rules for the assets the agent controls

def events(prefix, start, end):
    return build_event_specs_from_events(
        [ScenarioEvent(start=start, end=end)],
        prefix=prefix, base_input_file=inp, lead_hours=6, tail_hours=12,
    )

scenario = Scenario(
    inp_path=inp,
    observation_spec=[signal.node("T1").depth, signal.link("V1").current_setting],
    control_specs=[control.orifice("V1").discrete(0.0, 0.5, 1.0)],
    metrics=[signal.compose(
        name="overflow_volume", signals=(signal.node("T1").flooding_volume,),
        input_temporal="cumulative", time_transform="delta",
        aggregation="sum", negative_handling="clamp_zero", unit="m3",
    ).track_as_metric()],
    metric_reward=reward.weighted_step_penalty(overflow_volume=1.0, scale=1000.0),
    train_events=events("train", "2020-06-01T10:00", "2020-06-01T16:00"),
    eval_events=events("eval", "2020-07-12T08:00", "2020-07-12T14:00"),
    control_interval_sec=300,
)
spec = TrainingSpec(
    scenario=scenario,
    run=RunConfig(experiment_id="MyNetwork_PPO", run_id="first", output_root=Path("runs").resolve()),
    algorithm=PpoConfig(),
    topology=DistributedTopology.local_only(),
    training_iterations=20,
)
run_training_entrypoint(spec)
```

[Create a Scenario](docs/how_to/create_a_scenario.md) walks through this step
by step, including event catalogs.

## The environment on its own

<p align="center">
  <img src="notebooks/Tutorials/images/coco.png" alt="Pixel-art robot operating a valve on a drainage pipe" width="180">
</p>

`SwmmGym` takes the same signals, controls, metrics, and reward as a
`Scenario`, without the training layer:

```python
from swmm_pilot import control, reward, signal
from swmm_pilot.env import SwmmGym

env = SwmmGym(
    inp_path="my_network.inp",
    observation_spec=[signal.node("T1").depth, signal.link("V1").current_setting],
    control_specs=[control.orifice("V1").discrete(0.0, 0.5, 1.0)],
    control_interval_sec=300,
    metrics=[signal.volume_from_cumulative(
        "overflow_volume", [signal.node("T1").flooding_volume]).track_as_metric()],
    metric_reward=reward.weighted_step_penalty(overflow_volume=1.0, scale=1000.0),
)
obs, info = env.reset()
done = False
while not done:
    action = env.action_space.sample()  # replace with your agent or rule
    obs, reward_value, terminated, truncated, info = env.step(action)
    done = terminated or truncated
env.close()
print(info["episode_metrics"])
```

Each `reset()` starts a new SWMM simulation and each `step()` advances it by
one control interval. Only one simulation can be open per Python process.
[Use SwmmGym directly](docs/how_to/use_swmm_gym.md) covers events, action
encodings, custom rewards, and the multi-agent variant `SwmmMultiAgentGym`.

## Reproduce the paper

[`experiments/paper/README.md`](experiments/paper/README.md) retrains the
Astlingen PPO and SAC controllers and an optional Bellinge controller. It
selects checkpoints on validation and compares them with baselines on held-out
events. It uses fixed presets and event splits, and is independent of the
framework examples above. Use the tagged release
[`paper-water-v1`](https://github.com/FlAlbers/swmm_pilot/tree/paper-water-v1)
for reproduction; `main` keeps developing.

## Documentation

Read it at **<https://flalbers.github.io/swmm_pilot/>** (built from [`docs/`](docs/index.md)):

- [Introduction](docs/start/introduction.md) and [Quickstart](docs/start/quickstart.md)
- [Framework model](docs/concepts/framework_model.md): what goes in the scenario, the script, and the backend
- How-to guides: [create a scenario](docs/how_to/create_a_scenario.md),
  [use `SwmmGym` directly](docs/how_to/use_swmm_gym.md),
  [event catalogs](docs/how_to/use_event_catalogs.md),
  [train and override](docs/how_to/train_existing_scenario.md),
  [Slurm clusters](docs/how_to/run_training_on_cluster.md),
  [inspect results](docs/how_to/inspect_results_with_viewer.md)

## Citing

If you use SWMM-Pilot, please cite:

> Albers, F.; Henrichs, M.; Tränckner, J. SWMM-Pilot: A Configurable Experiment
> Framework for Reinforcement Learning in Urban Drainage Control. *Water*
> **2026**, submitted.

The manuscript is currently under peer review, so the title may still change.
This entry will be updated with the full reference and DOI once the article is
published. Until then, please also give the repository URL and the version you
used (for example the tag `paper-water-v1`).

## License

SWMM-Pilot is released under the [MIT License](LICENSE). The Astlingen and
Bellinge models and rainfall data are not part of this repository; they are
downloaded from their original sources and remain under their own terms.
