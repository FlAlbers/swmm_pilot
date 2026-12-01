# Development

Pages for working on `swmm_pilot` itself rather than using it.

```{toctree}
:maxdepth: 1

testing
release
```

The Web UI development guide is under [Web UI Development](../webui/dev.md).

## Helper scripts

`scripts/dev/` holds shell (`.sh`) and Windows (`.bat`) shortcuts that run from
any directory and use the active Python environment:

| Script | Does |
| --- | --- |
| `test` | runs pytest (`unit`, `integration`, `all`, `verbose`, or raw arguments) |
| `build_docs` | builds these docs with `sphinx -W` into `docs/_build/html` |
| `mlflow_ui` | starts the MLflow UI on the local tracking store (port 5000) |
| `webui_dev` | starts the web API and the frontend dev server |
| `webui_build` | builds the frontend into `src/swmm_pilot/webui_static/` |
| `webui_serve` | serves the built web UI with Python only |
| `cleanup_ray_tmp` | removes stale Ray session folders when no Ray process is running |

## Figures

`docs/figures/` holds the TikZ sources of the architecture figure and the
Astlingen schematic, shared with the paper. `docs/figures/standalone.tex`
explains how to rebuild a PNG with `pdflatex` and `pdftocairo`. The
architecture PNG is used by the README and these docs. The Astlingen PNG goes to
`notebooks/Tutorials/images/` for the tutorials.
