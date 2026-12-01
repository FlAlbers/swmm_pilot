# Web UI Static Assets

This package directory holds compiled frontend build output for the optional
`swmm_pilot[webui]` extension.

Source frontend lives under `frontend/`.

Typical developer flow:

1. `cd frontend`
2. `npm run build`
3. copy `frontend/dist/*` into this directory

The helper script `python -m scripts.web.build_webui_static` automates that
build-and-copy step.
