# Signals, Controls, and Rewards

`from swmm_pilot import signal, control, reward` returns the three builder
objects below. See [Define Signals and Controls](../how_to/define_signals_and_controls.md)
for usage.

## Signals and metrics

```{eval-rst}
.. automodule:: swmm_pilot.signal_builder
   :members:
```

## Controls

```{eval-rst}
.. automodule:: swmm_pilot.control_builder
   :members: control

.. autoclass:: swmm_pilot.env.control_contract.ControlSpec
   :no-index:
```

## Rewards

```{eval-rst}
.. automodule:: swmm_pilot.reward_builder
   :members:
```

Callable rewards from earlier versions, usable as `reward_fn`:

```{eval-rst}
.. automodule:: swmm_pilot.legacy_rewards
   :members:
```
