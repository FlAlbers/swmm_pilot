# Run Training on a Slurm Cluster

One training run can spread its rollout workers over several Slurm nodes.
`scripts/cluster/slurm_ray_train.sh` starts a Ray head on the first allocated
node and Ray workers on the others, runs your training command on the head, and
stops Ray when the job ends. `scripts/cluster/train_cluster.sbatch.template`
wraps it in a batch script.

Debug the training script locally or on one node first.

## Requirements

- the repository on a filesystem shared by all nodes; runs, generated SWMM
  inputs, and Ray storage must be visible everywhere
- one Python environment with `swmm_pilot` installed (`pip install -e ".[training,tracking]"`),
  available on every node
- the model inputs already in place. Compute nodes often have no internet, so
  run one short local training or `resolve_astlingen_runtime_input(...)` on the
  login node first to download the Astlingen files

## Set up the batch script

```bash
cp scripts/cluster/train_cluster.sbatch.template scripts/cluster/train_cluster.sbatch
mkdir -p runs/cluster      # Slurm opens the log files before the script runs
```

The copy is gitignored. Edit its `#SBATCH` lines (nodes, CPUs per node, time)
and set your environment, either in the file or exported before `sbatch`:

| Variable | Purpose |
| --- | --- |
| `SWMM_PILOT_PYTHON_MODULE` | **required**: the module to `module load`, for example `Python/3.12` |
| `SWMM_PILOT_MODULE_USE` | optional `module use` path |
| `SWMM_PILOT_VENV_ACTIVATE` | optional path to a venv `activate` script |
| `SWMM_PILOT_SHARED_ROOT` | where `data/` and `runs/` live; defaults to the submit directory |
| `MLFLOW_TRACKING_URI` | defaults to `sqlite:///$SWMM_PILOT_SHARED_ROOT/tracking/mlflow.db` |

## Submit

The first argument is the training module; the rest are passed to it.

```bash
sbatch scripts/cluster/train_cluster.sbatch scripts.train.astlingen_ppo --training-iterations 50
sbatch --nodes=3 scripts/cluster/train_cluster.sbatch scripts.train.astlingen_ppo
```

Any script in `scripts/train/` works. For worker counts, the template also maps
two environment variables to command-line flags. Only `astlingen_ppo`,
`astlingen_ppo_tune`, and `astlingen_multi_agent_ppo` accept these flags; other
scripts fail with "unrecognized arguments":

| Variable | Flag |
| --- | --- |
| `SWMM_PILOT_NUM_REMOTE_WORKERS` | `--num-remote-workers` |
| `SWMM_PILOT_EVALUATION_NUM_ENV_RUNNERS` | `--evaluation-num-env-runners` |

```bash
sbatch --export=ALL,SWMM_PILOT_NUM_REMOTE_WORKERS=64 scripts/cluster/train_cluster.sbatch scripts.train.astlingen_ppo
```

For other scripts, set `NUM_REMOTE_WORKERS` in the script itself.

## Sizing

- Each rollout worker is one SWMM process on one CPU core. Request at least
  workers + evaluation workers + 1 cores in total.
- More workers than training events do not help. The worker count is capped at
  the number of training-event partitions.
- Scale up in steps: local, then one node, then several nodes.

Interactive variant:

```bash
salloc --nodes=2 --ntasks-per-node=1 --cpus-per-task=48 --time=02:00:00
scripts/cluster/slurm_ray_train.sh python -m scripts.train.astlingen_ppo --training-iterations 5
```

## Outputs

- Slurm logs: `runs/cluster/<jobid>_out.log` and `_err.log`
- Training runs: `$SWMM_PILOT_SHARED_ROOT/runs/<experiment_id>/`
- MLflow: `$SWMM_PILOT_SHARED_ROOT/tracking/mlflow.db`

## When a job fails

- `srun python -c "import swmm_pilot; print(swmm_pilot.__file__)"`: is the
  package importable on every node, and from the right checkout?
- Is `runs/cluster/` present? Without it Slurm writes no logs at all.
- A trial that stays `PENDING` is asking for more CPUs than the allocation has.

## Advanced settings

| Variable | Default | Purpose |
| --- | --- | --- |
| `SWMM_PILOT_RAY_HEAD_HOST` | first node | Ray head hostname |
| `SWMM_PILOT_RAY_HEAD_PORT` | `6379` | Ray head port |
| `SWMM_PILOT_RAY_DASHBOARD_PORT` | `8265` | Ray dashboard port |
| `SWMM_PILOT_RAY_STARTUP_WAIT_S` | `10` | wait between startup steps |
| `SWMM_PILOT_SLURM_NODELIST` | — | node list if `SLURM_JOB_NODELIST` is missing (debugging only) |
| `SWMM_PILOT_AUTO_RAY_INIT` | `1` | set `0` to stop the driver from calling `ray.init` itself |
| `SWMM_PILOT_RAY_ADDRESS` | — | explicit Ray address for the driver |
