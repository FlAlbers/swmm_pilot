# Web UI Development

The Web UI has two parts:

- `src/swmm_pilot/webapi/`: a read-only FastAPI app over run directories
- `frontend/`: a React/Vite app, built into `src/swmm_pilot/webui_static/`

Run directories are the source of truth. MLflow is only linked to.

## Develop

Requirements: `pip install -e ".[webui]"`, Node.js with `npm`, and optionally
`tkinter` for the file picker.

```bash
cd frontend && npm install && cd ..
scripts/dev/webui_dev.sh      # API on :8000 plus the Vite dev server on :5173 (webui_dev.bat on Windows)
```

Without the script, start `python -m swmm_pilot.webapi` and `npm run dev`
(in `frontend/`) in two terminals. The dev server proxies `/api` to
`VITE_SWMM_PILOT_DEV_PROXY_TARGET`, which defaults to the local API.

## Build

```bash
python -m scripts.web.build_webui_static
```

This runs `npm run build` and copies `frontend/dist/` into
`src/swmm_pilot/webui_static/`. The built files are gitignored, so build them
before `python -m swmm_pilot.webui` or before packaging a wheel. If `npm` is not
on `PATH`, set `NPM_BIN`.

## API endpoints

| Endpoint | Returns |
| --- | --- |
| `GET /api/health` | status |
| `GET /api/experiments`, `/api/experiments/{experiment_id}` | experiments and their runs |
| `GET /api/runs`, `/api/runs/{run_id}` | run list and overview |
| `GET /api/runs/{run_id}/events` | episode artifacts per event |
| `GET /api/runs/{run_id}/report`, `/report/assets/{path}` | the run report and its images |
| `GET /api/runs/{run_id}/viewer`, `/viewer/detail`, `/viewer/payload` | viewer artifacts and playback data |
| `GET /api/runs/{run_id}/mlflow-link` | MLflow link, if configured |
| `POST /api/comparisons/runs` | metric comparison of selected runs |
| `GET /api/comparisons/events/{event_id}` | time series of one event across runs |
| `GET /api/viewer/custom/payload`, `/api/viewer/pick-file` | viewer for arbitrary `.inp`/`.out` files |

Interactive API docs are at <http://127.0.0.1:8000/docs>.
