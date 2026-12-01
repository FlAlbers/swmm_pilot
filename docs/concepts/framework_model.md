# Framework Model

Use this page when you want the mental model behind the normal `swmm_pilot`
workflow.

You do not need this page before your first training run. It is here to help
the rest of the docs feel more coherent.

## The short version

`swmm_pilot` is easiest to understand if you separate four ideas:

1. scenario defaults
2. event selection
3. training setup
4. backend execution

If you keep those ideas separate, most of the framework becomes much easier to
reason about.

## Architecture

```{image} ../figures/framework_architecture_compact.png
:alt: SWMM-Pilot architecture. Scenario and TrainingSpec feed the experiment orchestration, which configures RLlib/Ray and the SwmmGym environment runtime around PySWMM/SWMM and collects the experiment outputs.
:width: 100%
```

You write the two specifications at the top. SWMM-Pilot turns them into a run:
it prepares the event assignments, compiles the RLlib configuration, records
the run manifest, and launches the workers. During training, RLlib exchanges
actions and observations with the SWMM-Pilot environment runtime
(`SwmmGym` or `SwmmMultiAgentGym`), which steps PySWMM. All parts write to the
experiment outputs; MLflow tracking is optional.

## The normal flow

```{mermaid}
flowchart LR
    A[SWMM model] --> B[Scenario module]
    C[Manual events or event catalog] --> D[Training script]
    B --> D
    D --> E[TrainingSpec]
    E --> F[Training backend]
    F --> G[Runs, reports, tracking, Web UI]
```

In plain language:

- the scenario module defines the reusable task defaults
- the training script chooses the events and experiment settings
- the training script builds the `TrainingSpec` for one run
- the `TrainingSpec` packages the concrete task and training settings together
- the backend executes it

## 1. Scenario defaults

The scenario module is where the task itself should live.

That usually means:

- which SWMM model is used
- what the agent observes
- what the agent can control
- which metrics matter
- what the default reward means
- what the default control interval is

This is the part that should stay reusable across many experiments.

Good example:

- `src/swmm_pilot/scenarios/astlingen.py`

## 2. Event selection

Event selection answers a different question:

- which periods should be used for training?
- which periods should be used for evaluation?

That is why event selection is kept separate from scenario identity.

For example:

- the same scenario can use manual events
- the same scenario can use a catalog selection
- the same scenario can use a different year split later

So the event catalog is not the scenario. It is only one way to choose events
for that scenario.

## 3. Training setup

Once you have the task, you still need the run setup.

That is what `TrainingSpec` is for.

It combines:

- the concrete `Scenario`
- run naming and output location
- algorithm settings such as PPO or SAC
- worker topology
- evaluation behavior
- sampling behavior
- artifact writing
- checkpointing and tracking

This is the main framework-facing training object.

## 4. Backend execution

The backend is the last step, not the first one.

Most users should think in this order:

1. define or choose a scenario
2. choose train and eval events
3. build a `TrainingSpec`
4. let the backend run it

That is the reason the docs start with scenario and training workflows, not
with RLlib internals.

## What belongs where

This is the most important separation in the framework.

### Scenario module

Usually owns:

- reusable task defaults
- observation and control defaults
- default metrics and reward meaning
- the scenario builder

### Training script

Usually owns:

- event selection
- experiment naming
- hyperparameters
- tracking choices
- experiment-specific overrides

### Backend layer

Usually owns:

- compilation into the execution backend
- worker startup
- distributed execution details
- backend-specific runtime behavior

## Common confusion to avoid

### “Is the catalog the scenario?”

No.

The catalog is only an event source. The scenario is the task definition.

### “Should I start from RLlib config?”

Usually no.

Start from the scenario and training script. Backend knobs come later.

### “Where should a reward change go?”

If it is the normal default behavior of the task, keep it in the scenario
module.

If it is only for one experiment, put it in the training script.

## One concrete example

If you want to see the intended split in real files, read these together:

- `src/swmm_pilot/scenarios/astlingen.py`
- `scripts/train/astlingen_ppo_example.py`

Read them in this order:

1. scenario defaults in `astlingen.py`
2. experiment choices in `astlingen_ppo_example.py`

That pairing shows the main design idea of the framework better than any single
API reference page.

## Where to go next

- want the practical workflow:
  - [Train an Existing Scenario](../how_to/train_existing_scenario.md)
- want to build your own task:
  - [Create a Scenario](../how_to/create_a_scenario.md)
- want the beginner path:
  - [Introduction](../start/introduction.md)
- want lower-level details:
  - [Execution Paths](../advanced/backend_execution.md)
