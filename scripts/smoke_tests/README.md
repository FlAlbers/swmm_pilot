# Manual smoke tests

End-to-end checks that are too slow, too dependent on Ray or MLflow, or too
exploratory for `tests/`. Run them from the repository root with
`python -m scripts.smoke_tests.<name>`.

| Script | Checks |
| --- | --- |
| `smoke_test_rllib_init_test` | RLlib can build an algorithm around `SwmmGym` |
| `smoke_test_rllib_train_tune` | a short Ray Tune training run completes |
| `smoke_test_rllib_distributed_local` | distributed-style training with remote workers on one machine |
| `smoke_test_swmm_multi_agent_astlingen` | the Astlingen multi-agent setup trains end to end |
| `smoke_test_mlflow_tracker` | run-level MLflow tracking through `RunOrchestrator` (needs the `tracking` extra) |
| `smoke_test_q_learning_swmm` | a minimal tabular Q-learning loop on discretized observations |

`_shared.py` holds helpers used by these scripts and by the training examples.
Fast, deterministic checks belong in `tests/unit/` or `tests/integration/`.
