# Testing

```bash
python -m pip install -e ".[training,dev]"
python -m pytest tests/unit                 # fast, no SWMM simulation
python -m pytest tests/integration -s       # live SWMM runs; downloads the Astlingen .inp if missing
python -m pytest tests                      # everything
```

`scripts/dev/test.sh` / `test.bat` wrap the same commands (`unit`, `integration`,
`all`, `verbose`, or raw pytest arguments). The integration tests need internet
access on the first run to fetch the Astlingen model into `tests/data/`.

| Directory | Contains |
| --- | --- |
| `tests/unit/` | logic and contract tests without a SWMM simulation |
| `tests/integration/` | `SwmmGym`, orchestration, logging, and multiprocessing against real SWMM runs |
| `tests/data/` | committed fixtures; change only on purpose |
| `tests/_runtime_tmp/` | temporary outputs; never commit |

Focused runs, for example:

```bash
python -m pytest tests/integration/test_swmm_gym_contract.py -s
python -m pytest tests/integration/test_orchestration_direct_executor_adapter.py -s
```

## What to test

- Scenario and event changes: event selection, partitioning, metadata in the manifest
- Training changes: topology capping, batch sizing, event routing, RLlib compilation
- Environment changes: action decoding, observation order, reward payload, `info` and episode-summary keys
- Changes to observation order or `info` keys break saved policies and reports;
  update the tests together with the code

`scripts/smoke_tests/` holds manual end-to-end checks (short RLlib training,
MLflow, multi-agent) for changes that cross several layers.

## CI

GitLab CI (`.gitlab-ci.yml`) checks the archived paper results
(`python -m experiments.paper.verify_results`) and builds the docs with
`sphinx-build -W`. It does not run the pytest suite, so run the relevant tests
locally.
