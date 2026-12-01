# Test fixtures

Stable inputs for pytest. Change them only when the fixture itself is meant to
change; tests write their outputs to `tmp_path`.

- `swmm_test.inp`: small model for unit and integration tests
- `astlingen/`: only the project's dry-weather hotstart file
  (`Astlingen_SWMM_hotstart_DWF.hsf`) is committed. `tests/conftest.py` copies
  the upstream model and rainfall files from `data/tutorial/astlingen/` or
  downloads them from the upstream Astlingen repository on first use; they are
  gitignored and not redistributed.
