# Inspect Results

Every run is self-contained under `runs/<experiment_id>/<trial>/`
([layout](../start/quickstart.md#outputs)). You can read those files directly,
or use the optional Web UI or MLflow.

## Files

- `progress.csv`: one row per iteration with training and validation metrics,
  for example `val/metric/cso_volume`
- `report/`: post-training report written by the example scripts. Rebuild it
  with `swmm_pilot.reporting.build_run_report(trial_dir)`.
- `artifacts/eval/`: per-event, per-step CSV logs and SWMM `.out`/`.rpt` files
  from validation episodes
- `run_manifest.json`, `scenario/`: the configuration and the exact events of
  the run

## Web UI

The Web UI lists experiments and runs, shows reports, compares runs on shared
events, and plays back episode files on the network map. It only reads run
directories; it does not start training.

In a source checkout, the frontend must be built once. This needs Node.js and
npm:

```bash
python -m pip install -e ".[webui]"
python -m scripts.web.build_webui_static   # builds frontend/ into src/swmm_pilot/webui_static/
python -m swmm_pilot.webui
```

Then open <http://127.0.0.1:8000>. Without the build step, that address only
returns a JSON status message.

| Variable | Default | Purpose |
| --- | --- | --- |
| `SWMM_PILOT_WEB_RUN_ROOTS` | `<repo>/runs` | run directories to scan, separated by `;` on Windows and `:` elsewhere. Set it when training used `SWMM_PILOT_SHARED_ROOT` |
| `SWMM_PILOT_REPO_ROOT` | repository root | base for the default run root |
| `SWMM_PILOT_MLFLOW_UI_URL` | — | link to an MLflow UI. Set it explicitly for the default SQLite tracking store |

The file picker needs Python's `tkinter`. Without it, enter paths by hand.

## MLflow

With the `tracking` extra installed, the example scripts log to
`tracking/mlflow.db`. View it with:

```bash
mlflow ui --backend-store-uri sqlite:///tracking/mlflow.db --port 5000
```
