# Reproducing the study experiments

## TL;DR: Astlingen

[Install Python dependencies](#1-install), [download the Astlingen inputs](#2-obtain-and-verify-model-inputs),
[train PPO and SAC](#3-train), [test the selected checkpoints](#4-test-the-selected-controllers-on-held-out-events),
then [run the three baselines and build the report](#5-run-the-baselines-and-summarize).
Open `runs/comparison_test/index.html`. Allow about three hours for training
on study hardware. The reproduction workflow uses local files instead of
external experiment tracking. No GPU or pretrained weights are required.

## Study setup

Run the commands from the repository root. Inputs go in `assets/` and
outputs in `runs/` by default; see [Use your own paths](#use-your-own-paths)
to change them. The report uses results from your training, test, and
baseline runs.

| Preset | Training | Validation | Held-out test | Validation interval | Study training time |
| --- | ---: | ---: | ---: | --- | ---: |
| `astlingen_ppo` | 100 events | 20 events | 19 events | Every 5 iterations | ~75 min |
| `astlingen_sac` | 100 events | 20 events | 19 events | Every 20 iterations | ~97 min |

Each preset uses training seed 777 and a budget of 500,000 sampled control
steps. Training times include validation during training, but not separate
held-out evaluation or baselines.

| Result | Where to reproduce it |
| --- | --- |
| Astlingen held-out test (Table 7, Figure 5) | [Train](#3-train), [test](#4-test-the-selected-controllers-on-held-out-events), and [build the comparison](#5-run-the-baselines-and-summarize). |
| Astlingen validation (Table 7, Figure 6) | The same report shows validation curves; see [Validation comparison](#compare-the-validation-events) for the full per-event comparison. |
| Action-penalty sensitivity (Figure 9) | [Train and evaluate the penalty variants](#repeat-the-action-penalty-experiment). |
| Second network (§5.6) | [Bellinge reproduction](#advanced-reproduction-bellinge). |

**Hardware:** Allow **16 CPU slots** and **32 GB of RAM** for one Astlingen
training run at a time. No GPU is needed. Keep the default worker counts
for reproduction.

<details>
<summary>Study hardware and resource notes</summary>

The primary Astlingen runs used Debian 12 compute nodes with two Intel
Xeon E5-2680 v3 CPUs at 2.50 GHz, 24 physical cores (48 logical CPUs), and
500 GiB of RAM per node. The training and held-out test workflow was also
exercised on a 32 GB Windows machine, one controller at a time. A 16 GB
configuration has not been verified.

The preset uses 10 training workers, 5 validation workers, and one
driver/learner. If Ray sees fewer than 16 CPU slots, the trial can stay
[`PENDING`](https://docs.ray.io/en/latest/tune/tutorials/tune-resources.html).
Changing the worker count can change the sampling. Runtime and results can
vary with hardware, library builds, and sampling, even with a fixed seed.

Allow several GB of free disk space for the experiment outputs in addition to
the Python environment. As a reference, Astlingen training outputs used about
0.4 GB for PPO and 0.6–0.8 GB for SAC, including retained checkpoints.

</details>

## 1. Install

Use 64-bit Python 3.12, the tested version for this guide. Linux is the
reference platform for training. On Windows, WSL2 lets you follow the
Linux commands. If using WSL2,
keep the checkout and workspace under your Linux home directory rather than
under `/mnt/c` to avoid [cross-filesystem I/O overhead](https://learn.microsoft.com/en-us/windows/wsl/setup/environment#file-storage).

Clone the tagged release `paper-water-v1`, the code version used for the
manuscript, into the directory where you want to keep the project. The
`main` branch continues development and may change these scripts. If you
already have a checkout, run `git checkout paper-water-v1` before setting up
the environment.

```sh
git clone --branch paper-water-v1 --depth 1 https://github.com/FlAlbers/swmm_pilot.git
cd swmm_pilot
```

Git reports a "detached HEAD" after cloning a tag; that is expected.

Allow a few minutes for the first install while pip downloads and installs
PyTorch and the other dependencies.

**Linux or WSL2**

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[training]" -r experiments/paper/requirements-reference.txt
```

<details>
<summary>Native Windows (PowerShell)</summary>

Native Windows is an option for local runs, but
[Ray's Windows support is beta](https://docs.ray.io/en/latest/ray-overview/installation.html#windows-support).
Use a short checkout and output path because Ray creates nested trial and
checkpoint folders.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[training]" -r experiments/paper/requirements-reference.txt
```

If activation is blocked, use `.\.venv\Scripts\python.exe` in place of
`python` in the install and run commands. If the PyTorch install fails with
`WinError 206` (path too long), create the environment at a shorter path, such
as `$HOME\swp`, and use its Python interpreter instead.

For commands split across lines with a trailing `\`, join the lines and omit
the backslashes in PowerShell.

</details>

<details>
<summary>Anaconda or Miniconda</summary>

If you already use Conda, use a fresh Conda environment instead of `.venv`.

```sh
conda create --name swmm-pilot-paper python=3.12 pip
conda activate swmm-pilot-paper
python -m pip install -e ".[training]" -r experiments/paper/requirements-reference.txt
```

</details>

The requirements pin the main packages, not every transitive dependency.
To opt into MLflow, install the `[tracking]` extra separately and pass
`--tracking-uri URI` to the training command.

On Linux or WSL2, you can avoid downloading CUDA packages by installing the
[CPU build of PyTorch](https://download.pytorch.org/whl/cpu/torch/) in your
activated environment **before** running the project install command:

```sh
python -m pip install "torch==2.13.0+cpu" --index-url https://download.pytorch.org/whl/cpu
```

## 2. Obtain and verify model inputs

Download the Astlingen model, rainfall inputs, and equal-filling-degree (EFD)
rules from their upstream source:

```sh
python -m experiments.paper.assets astlingen --download-astlingen assets/astlingen
```

The downloader uses the [pinned Astlingen revision](https://github.com/open-toolbox/SWMM-Astlingen/tree/e226b03fd4a3b91542476c314dc533c7549d1824).
If an earlier download fails verification, use an empty download directory.

Verification checks the model and companion files against
[`reference/assets.json`](reference/assets.json). If the upstream files
change, obtain the matching versions rather than disabling verification.

The study episode reports record **SWMM 5.2.4** as the simulation engine.
The Astlingen model's source version, EPA-SWMM 5.1.013, describes the model's
origin, not the engine used for these runs. To check your installed engine
through the SWMM toolkit, run:

```sh
python -c "from swmm.toolkit import solver; print(solver.swmm_get_version())"
```

The build number for SWMM 5.2.4 is `52004`.

## 3. Train

Training uses the fixed event IDs, order, and simulation windows in
[`reference/astlingen_events.json`](reference/astlingen_events.json). This
file holds the output of the event catalogue, splitting, and curation
steps; the guide does not rerun them. Astlingen's event-split seed is
410, distinct from the training seed 777.

Observations, controls, rewards, and algorithm settings are defined in
[`reference/presets.json`](reference/presets.json). The original trial paths
are recorded separately in [`reference/provenance.json`](reference/provenance.json).
Astlingen's tank depths, junction depths, and rainfall features are clipped
to `[0, 2]` after scaling.
The scripts prepare a working copy of the SWMM input with embedded control
rules removed so the learned policy controls the actuators. The original
input is left unchanged.

**Check the setup first.** This verifies the model inputs and previews PPO
without launching training or simulating an event:

```sh
python -m experiments.paper.train astlingen_ppo --input assets/astlingen/Astlingen_SWMM.inp --run-id ppo_preview --dry-run
```

In the `astlingen_ppo_setup` line, check for `training_events: 100`,
`validation_events: 20`, and `total_rollout_workers: 10`. The preview writes
a provenance record, not a checkpoint. If you repeat it, use a new preview ID.
To preview SAC instead, use `astlingen_sac` and `--run-id sac_preview`.

**Train the two controllers:**

```sh
python -m experiments.paper.train astlingen_ppo --input assets/astlingen/Astlingen_SWMM.inp --run-id training_paper_astlingen_ppo
python -m experiments.paper.train astlingen_sac --input assets/astlingen/Astlingen_SWMM.inp --run-id training_paper_astlingen_sac
```

Each command writes the configuration, progress, validation episodes, and
checkpoints under `runs/`. It prints the trial directory for reference. For
a rerun in the same workspace, pass a new `--run-id`.

The primary runs use zero action penalty. See the optional
[action-penalty experiment](#repeat-the-action-penalty-experiment) for the
sensitivity runs.

## 4. Test the selected controllers on held-out events

These commands load the checkpoints selected during training and replay
them on the 19 held-out events. The required `--validation-selected` flag
confirms that the test events were not used to choose the checkpoint.

```sh
python -m experiments.paper.evaluate astlingen_ppo --input assets/astlingen/Astlingen_SWMM.inp --run-id Paper_test_astlingen_ppo --validation-selected
python -m experiments.paper.evaluate astlingen_sac --input assets/astlingen/Astlingen_SWMM.inp --run-id Paper_test_astlingen_sac --validation-selected
```

- **Selection:** Training records the checkpoint with the lowest total CSO
  on the validation events in `paper_checkpoint_selection.json`, breaking
  ties by earliest iteration. To [choose a different checkpoint](#choose-a-different-validation-checkpoint),
  do it before testing. Load only trusted checkpoints: pickle files can execute code.
- **Paths:** If you used a custom training run ID, set `--training-run-id` or
  pass the printed trial directory with `--trial`. The test's own `--run-id`
  names its output directory under `runs/`, which contains the event logs
  and `aggregate/paper_event_metrics.csv`.
- **Runtime:** Five workers run by default, with progress printed as each
  event completes. With `--workers 1`, SAC took about 11 minutes on Linux.
- **Recovery:** If all events finished but the summary was interrupted, run
  `python -m experiments.paper.summarize runs/Paper_test_astlingen_ppo` (or
  use the SAC output directory). Incomplete events are rejected.

## 5. Run the baselines and summarize

Baselines show how the network behaves without a learned policy. Use the
same events as the trained controllers so differences in rainfall do not
drive the comparison. Pass the original `.inp`, not the stripped copy used
by training. The scripts prepare a working input for each event with its
simulation window and rainfall references, then simulate every event in the
requested split. They do not train or load an agent.

- **Uncontrolled (Astlingen):** Remove embedded control rules; actuators stay under the model's default behavior.
- **Fixed (Astlingen):** Keep the original fixed-setting rules.
- **EFD (Astlingen):** Replace embedded rules with the downloaded EFD rules.

On Linux, Fixed and Uncontrolled each took about 3 minutes with four workers
for the 19 test events; EFD took about 10 minutes with one worker. The commands
below use five workers by default.

```sh
python -m experiments.paper.baselines astlingen uncontrolled --input assets/astlingen/Astlingen_SWMM.inp --split test --run-id baseline_uncontrolled
python -m experiments.paper.baselines astlingen fixed --input assets/astlingen/Astlingen_SWMM.inp --split test --run-id baseline_fixed
python -m experiments.paper.baselines astlingen efd --input assets/astlingen/Astlingen_SWMM.inp --split test --run-id baseline_efd
```

**Build your comparison report.** After evaluating the selected PPO and SAC
checkpoints and running the three baselines, run:

```sh
python -m experiments.paper.compare
```

Open `runs/comparison_test/index.html` for two views of the same checkpoints:

- **Validation (20 events):** See the selected iteration, total CSO volume,
  and how validation CSO changed as each controller sampled more control
  steps, using the results from the PPO and SAC training runs.
- **Held-out test (19 events):** Compare those checkpoints with EFD, Fixed,
  and Uncontrolled using plots of total and per-event CSO. These events are
  not used for checkpoint selection.

Differences from EFD are calculated within each split. The report includes
[validation baselines](#compare-the-validation-events) when available. Plots
are saved as PDF, SVG, and PNG alongside the report.

**Check your results** in `runs/comparison_test/`:

- `controller_summary.csv` should have five controller rows: PPO, SAC, EFD,
  Fixed, and Uncontrolled.
- `event_comparison.csv` should have 19 rows, one per held-out event, with a
  CSO volume for each of those five controllers.
- `validation_summary.csv` and `validation_trajectory.csv` contain the
  checkpoint summary and training history when those results are available.

These checks confirm event coverage, not a required ranking or exact match.
For reference, the published totals are in
[`reference/test_controller_summary.csv`](reference/test_controller_summary.csv).

## Compare the validation events

Step 5 already shows the validation curves from training. For per-event CSO
and actuator setting-change counts, run the selected checkpoints and the
three baselines on the 20 validation events, then compare only those results.

<details>
<summary>Commands for the full Astlingen validation comparison</summary>

```sh
python -m experiments.paper.evaluate astlingen_ppo --input assets/astlingen/Astlingen_SWMM.inp --split validation --run-id ppo_validation
python -m experiments.paper.evaluate astlingen_sac --input assets/astlingen/Astlingen_SWMM.inp --split validation --run-id sac_validation
python -m experiments.paper.baselines astlingen uncontrolled --input assets/astlingen/Astlingen_SWMM.inp --split validation --run-id baseline_uncontrolled_validation
python -m experiments.paper.baselines astlingen fixed --input assets/astlingen/Astlingen_SWMM.inp --split validation --run-id baseline_fixed_validation
python -m experiments.paper.baselines astlingen efd --input assets/astlingen/Astlingen_SWMM.inp --split validation --run-id baseline_efd_validation
python -m experiments.paper.compare --run PPO=runs/ppo_validation --run SAC=runs/sac_validation --run EFD=runs/baselines/baseline_efd_validation --run Fixed=runs/baselines/baseline_fixed_validation --run Uncontrolled=runs/baselines/baseline_uncontrolled_validation --output runs/comparison_validation
```

Open `runs/comparison_validation/index.html`. The `_validation` baselines
also appear in the validation section of the Step 5 report when rebuilt.

</details>

## Repeat the action-penalty experiment

Use the `ppo_validation` and `sac_validation` outputs from the
[validation comparison](#compare-the-validation-events) as the zero-penalty
points. Then train both algorithms with weights 5, 10, and 25. The weight
penalizes the magnitude of changes in actuator settings. Allow about nine
hours for all six additional training runs if run sequentially on study
hardware.

For example, train PPO with weight 25 and evaluate its selected checkpoint
on validation:

```sh
python -m experiments.paper.train astlingen_ppo --input assets/astlingen/Astlingen_SWMM.inp --run-id ppo_pen25 --action-penalty 25
python -m experiments.paper.evaluate astlingen_ppo --input assets/astlingen/Astlingen_SWMM.inp --training-run-id ppo_pen25 --action-penalty 25 --split validation --run-id ppo_pen25_validation
```

For the other PPO weights, replace `25` in both commands, including the run
IDs. For SAC, use `astlingen_sac` and replace the `ppo_` run ID prefixes
with `sac_`. Compare the eight validation outputs:

```sh
python -m experiments.paper.compare --run PPO-0=runs/ppo_validation --run PPO-5=runs/ppo_pen5_validation --run PPO-10=runs/ppo_pen10_validation --run PPO-25=runs/ppo_pen25_validation --run SAC-0=runs/sac_validation --run SAC-5=runs/sac_pen5_validation --run SAC-10=runs/sac_pen10_validation --run SAC-25=runs/sac_pen25_validation --action-penalty-plot --output runs/comparison_action_penalty
```

Open `runs/comparison_action_penalty/index.html` for a Figure 9-style plot
of your runs' validation CSO versus actuator setting changes. The plot and
its source data, `action_penalty_summary.csv`, are saved in the same folder.

## Use your own paths

- **Model inputs:** Change the directory passed to `--download-astlingen` or
  `--download-bellinge`, then use the downloaded model path with `--input`.
  If you already have the inputs, keep the model and its companion files
  together and verify them first, for example with
  `python -m experiments.paper.assets astlingen --input "/path/to/Astlingen_SWMM.inp"`.
- **Training and evaluation outputs:** The default is `runs/`.
  Add `--workspace "reproduction_outputs"` (or an absolute path) to the
  training, policy evaluation, and baseline commands to place `runs/` under
  that directory. For a custom comparison, pass one `--run ALIAS=RUN_ROOT`
  per controller and an `--output` directory. Use evaluations of the same split.
- **Report destination:** Use `--output` to choose where the comparison
  writes its report, plots, and tables.

Keep paths that contain spaces in quotes.

## Choose a different validation checkpoint

To override the automatic selection, pass the printed trial directory and
an iteration with completed validation and a saved checkpoint. Choose it
before running the held-out test. Omit `--iteration` to restore the automatic
selection.

```sh
python -m experiments.paper.select_checkpoint "<TRIAL_DIRECTORY>" --iteration 20
```

## Advanced reproduction: Bellinge

This optional experiment runs PPO and a native-control baseline on a second
drainage network. It uses 50 training events and 5 validation events, with
no held-out test split. Follow the [shared installation instructions](#1-install),
then run the commands below from the repository root. You do not need the
Astlingen inputs or any pretrained controller. The comparison reads PPO
validation results directly from the selected training checkpoint's event logs.

**Runtime and hardware.** Plan for an overnight run: PPO training took about
**11 hours**, including validation, on the study's Linux compute node.
Bellinge's model has **1,015 conduits**, versus 23 in Astlingen, so the same
step budget is more computationally demanding.
The native-control baseline took about **4 minutes** with five workers.
Use a single Linux machine with **16 CPU slots** and no GPU for the default
setup: 10 training workers, 5 validation workers, and one driver/learner.

### Download Bellinge inputs

```sh
python -m experiments.paper.assets bellinge --download-bellinge assets/bellinge
```

This fetches `7_SWMM.zip` from [DTU's Models dataset, version 2](https://doi.org/10.11583/DTU.12513428.v2).
It extracts only `BellingeSWMM_v021_nopervious.inp` and
`rg_bellinge_Jun2010_Aug2021.dat`. It points the model at the local rainfall
file and verifies both before saving them together. Existing matching files
are reused.

If the automatic download cannot reach DTU, download the ZIP from the dataset
page in your browser. Substitute your ZIP's path here; you do not need to
unpack it first.

```sh
python -m experiments.paper.assets bellinge --download-bellinge assets/bellinge --archive "/path/to/7_SWMM.zip"
```

If you already have both files in the same directory, verify them with
`python -m experiments.paper.assets bellinge --input "/path/to/BellingeSWMM_v021_nopervious.inp"`
and use that model path in the remaining commands.

### Train PPO

```sh
python -m experiments.paper.train bellinge_ppo --input assets/bellinge/BellingeSWMM_v021_nopervious.inp --run-id bellinge_ppo
```

The preconfigured script uses the fixed [Bellinge event windows](reference/bellinge_events.json)
and [study settings](reference/presets.json) for 500,000 sampled control steps.
It strips the embedded controls from a working copy so PPO controls the
actuators, then automatically selects
a checkpoint using validation overflow. The report uses the five event logs
already saved at that iteration under the training trial's `artifacts/eval/`.
No separate PPO replay is needed. To use a different completed validation
iteration, follow the
[checkpoint override instructions](#choose-a-different-validation-checkpoint).

### Run the native-control baseline

```sh
python -m experiments.paper.baselines bellinge native --input assets/bellinge/BellingeSWMM_v021_nopervious.inp --split validation --run-id bellinge_native
```

The baseline keeps the original model's embedded rules and simulates the
same five events without loading an agent. Compare the saved PPO validation
results with the baseline:

```sh
python -m experiments.paper.compare --scenario bellinge
```

Open `runs/comparison_bellinge/index.html` to compare CSO volume at the basin
outlet on the five validation events. This is not a held-out test. For a
custom training run ID, give the printed trial directory with
`--run PPO=TRIAL_DIRECTORY`, the baseline directory with `--run Native=BASELINE_DIRECTORY`,
and an `--output` directory, instead of `--scenario bellinge`.
