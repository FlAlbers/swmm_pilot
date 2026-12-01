# Quickstart

Train a PPO controller on the Astlingen benchmark and find its outputs.
For what the framework does, see the [Introduction](introduction.md).

## Requirements

- Python 3.12 (tested), from a clone of the repository
- About 12 CPU cores: the example uses 10 parallel SWMM workers. On a smaller
  machine, lower `NUM_REMOTE_WORKERS` in the script; otherwise Ray waits for
  resources and the run stays `PENDING`.
- Internet access on the first run. The Astlingen model and rainfall files are
  downloaded from GitHub into `data/tutorial/astlingen/`.
- No GPU

## Install

```bash
python -m pip install -e ".[training]"
```

Add `tracking` (`".[training,tracking]"`) if you want MLflow. Without it, the
script runs but records nothing in MLflow.

## Run

```bash
python -m scripts.train.astlingen_ppo_example --training-iterations 10
```

The script selects 2000 events with more than 5 mm of rain from the bundled
event catalog. It builds the Astlingen `Scenario` and a `TrainingSpec`, trains
PPO, and writes a short report. Each iteration samples a batch of SWMM episodes;
validation runs every 5 iterations.

## Outputs

```text
runs/Astlingen_PPO/
└── <run_id>_<hash>_00000/        one trial
    ├── run_manifest.json         configuration and provenance of the run
    ├── scenario/                 train/eval event lists and prepared inputs
    ├── progress.csv, result.json training and validation metrics per iteration
    ├── checkpoint_000000/ …      RLlib checkpoints, numbered in order (one every 5 iterations)
    ├── artifacts/eval/           per-event CSV logs and SWMM files from validation
    └── report/                   post-training report
```

`SWMM_PILOT_SHARED_ROOT` moves this whole tree, together with the event catalog
lookup and the generated inputs, to another directory. Leave it unset for a
first run.

## Next

- [Astlingen PPO Example](astlingen_ppo_example.md): what each part of the script configures
- [Inspect Results](../how_to/inspect_results_with_viewer.md): browse runs in the Web UI
- [Create a Scenario](../how_to/create_a_scenario.md): set up your own network
