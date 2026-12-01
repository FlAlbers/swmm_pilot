# Release Checklist

1. Run the unit tests, the integration tests for runtime changes, and the smoke
   tests if training, tracking, or cluster workflows changed (see [Testing](testing.md)).
2. Build the docs strictly, as CI does:

   ```bash
   python -m pip install -e ".[docs]"
   sphinx-build -W --keep-going -b html docs docs/_build/html
   ```

3. Check that the install table in `README.md` matches the extras in
   `pyproject.toml` (`training`, `tracking`, `notebooks`, `webui`, `video`,
   `dev`, `docs`, `all`).
4. Check that the scripts and notebooks referenced in the docs still run with
   the documented arguments.
5. Build the web UI before packaging a wheel: `python -m scripts.web.build_webui_static`.
   The built files are gitignored and are otherwise missing from the wheel.
6. Bump `version` in `pyproject.toml` and `release` in `docs/conf.py`.
7. Make sure no generated output is included: `runs/`, `tracking/`, `build/`,
   `dist/`, `docs/_build/`, `tests/_runtime_tmp/`.
