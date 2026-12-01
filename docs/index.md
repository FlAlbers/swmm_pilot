# SWMM-Pilot Documentation

SWMM-Pilot is a configurable experiment framework for reinforcement learning in
SWMM-based urban drainage control. A `Scenario` defines the control problem, a
`TrainingSpec` defines how it is learned, and the framework runs both through
RLlib/Ray and PySWMM while recording every run.

**New here?** Read the [Introduction](start/introduction.md), run the
[Quickstart](start/quickstart.md), then follow
[Create a Scenario](how_to/create_a_scenario.md) for your own network.

| I want to… | Read |
| --- | --- |
| understand what goes where | [Framework Model](concepts/framework_model.md) |
| train an existing scenario or change one experiment | [Train an Existing Scenario](how_to/train_existing_scenario.md) |
| set up my own network | [Create a Scenario](how_to/create_a_scenario.md), [Signals and Controls](how_to/define_signals_and_controls.md), [Event Catalogs](how_to/use_event_catalogs.md) |
| run on a Slurm cluster | [Run Training on a Cluster](how_to/run_training_on_cluster.md) |
| look at results | [Inspect Results](how_to/inspect_results_with_viewer.md) |
| use the environment without the training layer | [SwmmGym](advanced/swmm_gym.md) |
| pass raw RLlib settings | [Training Overrides](advanced/training_overrides.md) |
| look up a class or function | [API Reference](reference/index.md) |
| reproduce the paper | [`experiments/paper/README.md`](https://github.com/FlAlbers/swmm_pilot/blob/paper-water-v1/experiments/paper/README.md) |

```{toctree}
:maxdepth: 2
:caption: Start
:hidden:

start/introduction
start/quickstart
start/astlingen_ppo_example
```

```{toctree}
:maxdepth: 2
:caption: Concepts
:hidden:

concepts/framework_model
```

```{toctree}
:maxdepth: 2
:caption: How To
:hidden:

how_to/create_a_scenario
how_to/define_signals_and_controls
how_to/use_event_catalogs
how_to/train_existing_scenario
how_to/run_training_on_cluster
how_to/inspect_results_with_viewer
```

```{toctree}
:maxdepth: 2
:caption: Advanced
:hidden:

advanced/swmm_gym
advanced/training_overrides
advanced/backend_execution
```

```{toctree}
:maxdepth: 2
:caption: API Reference
:hidden:

reference/index
```

```{toctree}
:maxdepth: 2
:caption: Development
:hidden:

development/index
webui/dev
```
