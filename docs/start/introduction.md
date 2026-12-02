# Introduction

SWMM-Pilot is a framework for reinforcement learning (RL) experiments on SWMM
drainage models. It is aimed at users who know SWMM and want to train and
compare controllers, such as orifice or pump settings that reduce combined sewer
overflow (CSO), without assembling the RLlib, Ray, and PySWMM plumbing
themselves.

## How the pieces fit together

```{mermaid}
flowchart LR
    A[SWMM model] --> B[Scenario]
    C[Event catalog or manual events] --> B
    B --> D[TrainingSpec]
    D --> E[RLlib / Ray]
    E <--> F[SwmmGym + PySWMM]
    E --> G[Runs: manifest, checkpoints, metrics, episode files, report]
```

- A **`Scenario`** defines the task: model, observations, controls, metrics,
  reward, and the training and validation events.
- A **`TrainingSpec`** defines one run: algorithm, workers, validation,
  checkpoints, tracking, and output location. The framework compiles it into an
  RLlib run.
- **`SwmmGym`** is the Gymnasium environment that drives SWMM through PySWMM.
  In a training run, each RLlib worker steps its own `SwmmGym`. You can also
  use it directly, with your own agent, a rule-based controller, or another RL
  library; see [Use SwmmGym Directly](../how_to/use_swmm_gym.md).

## Terms used in these docs

**Event**
: A simulation period, usually one rainfall event plus lead and tail hours.
  One event is one **episode**.

**Event catalog**
: A JSON file listing rainfall events with depth, duration, and intensity, used
  to select training and validation events reproducibly. It is an event source,
  not part of the scenario's identity.

**Control step**
: One agent decision followed by one SWMM advance over the control interval,
  for example 300 s. This is a Gymnasium `step()`, not a SWMM routing step.

**Signal**
: A named value read from SWMM, such as a node depth, a link setting, or a rain
  gauge total. Signals are used for observations, metrics, and logging.

**Metric**
: A signal aggregated over each control step and episode, for example CSO
  volume in m³. Rewards are usually built from metrics.

**Rollout worker**
: One process running one SWMM simulation for data collection. Each worker
  needs one CPU core.

**Run / trial**
: One training execution. It is written to `runs/<experiment_id>/<trial>/`.

## Main packages

| Package | Contains |
| --- | --- |
| `swmm_pilot.signal`, `.control`, `.reward` | builders for observations, actuator controls, and rewards |
| `swmm_pilot.scenario_tools` | `Scenario`, events, and event catalogs |
| `swmm_pilot.scenarios` | ready-made Astlingen and Bellinge scenarios |
| `swmm_pilot.training` | `TrainingSpec`, its config objects, and `run_training_entrypoint` |
| `swmm_pilot.env` | `SwmmGym` and `SwmmMultiAgentGym`, usable without the training layer |
| `swmm_pilot.webui` | optional browser-based run inspection |

## Next

Run the [Quickstart](quickstart.md), then read the
[Framework Model](../concepts/framework_model.md) or go straight to
[Create a Scenario](../how_to/create_a_scenario.md). To step the environment
with your own agent instead, start with
[Use SwmmGym Directly](../how_to/use_swmm_gym.md).
