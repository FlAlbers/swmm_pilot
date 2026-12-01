# Orchestration Reference

`RunSpec -> RunOrchestrator -> ExecutionAdapter -> SwmmGym` is the simulation
path without training, used for baselines and checkpoint evaluation. Training
uses `TrainingSpec` instead; see [Execution Paths](../advanced/backend_execution.md).

```{eval-rst}
.. automodule:: swmm_pilot.orchestration.backends.adapter_base
   :members:
   :show-inheritance:
```

```{eval-rst}
.. automodule:: swmm_pilot.orchestration.orchestration_models
   :members:
   :show-inheritance:
```

```{eval-rst}
.. automodule:: swmm_pilot.orchestration.scheduler_context
   :members:
   :show-inheritance:
```

```{eval-rst}
.. automodule:: swmm_pilot.orchestration.event_partitioning
   :members:
   :show-inheritance:
```

```{eval-rst}
.. automodule:: swmm_pilot.orchestration.event_materialization
   :members:
   :show-inheritance:
```

```{eval-rst}
.. automodule:: swmm_pilot.orchestration.orchestrator
   :members:
   :show-inheritance:
```

```{eval-rst}
.. automodule:: swmm_pilot.orchestration.backends.direct_executor.adapter
   :members:
   :show-inheritance:
```

