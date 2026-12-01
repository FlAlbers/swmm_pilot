"""Typed control builders for Python-side ergonomics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from swmm_pilot.env.control_contract import ControlSpec


@dataclass(frozen=True)
class _SettingTargetBuilder:
    asset_type: str
    target_name: str

    def continuous(self, low: float, high: float) -> ControlSpec:
        return ControlSpec(
            asset_type=self.asset_type,
            target_name=self.target_name,
            control_field="setting",
            action_mode="continuous",
            bounds=(float(low), float(high)),
        )

    def binary(self, low: float = 0.0, high: float = 1.0) -> ControlSpec:
        return ControlSpec(
            asset_type=self.asset_type,
            target_name=self.target_name,
            control_field="setting",
            action_mode="binary",
            discrete_values=(float(low), float(high)),
        )

    def discrete(self, *values: float) -> ControlSpec:
        if len(values) < 2:
            raise ValueError("Discrete control specs require at least two values.")
        return ControlSpec(
            asset_type=self.asset_type,
            target_name=self.target_name,
            control_field="setting",
            action_mode="discrete",
            discrete_values=tuple(float(value) for value in values),
        )

    def discrete_from(self, values: Sequence[float]) -> ControlSpec:
        if len(values) < 2:
            raise ValueError("Discrete control specs require at least two values.")
        return ControlSpec(
            asset_type=self.asset_type,
            target_name=self.target_name,
            control_field="setting",
            action_mode="discrete",
            discrete_values=tuple(float(value) for value in values),
        )


class _ControlBuilder:
    def conduit(self, target_name: str) -> _SettingTargetBuilder:
        return _SettingTargetBuilder("conduit", target_name)

    def pump(self, target_name: str) -> _SettingTargetBuilder:
        return _SettingTargetBuilder("pump", target_name)

    def orifice(self, target_name: str) -> _SettingTargetBuilder:
        return _SettingTargetBuilder("orifice", target_name)

    def weir(self, target_name: str) -> _SettingTargetBuilder:
        return _SettingTargetBuilder("weir", target_name)

    def outlet(self, target_name: str) -> _SettingTargetBuilder:
        return _SettingTargetBuilder("outlet", target_name)


#: Control builder: ``control.orifice(id)``, ``.pump``, ``.weir``, ``.outlet``,
#: ``.conduit``, each followed by ``.discrete(...)``, ``.discrete_from(...)``,
#: ``.binary(...)`` or ``.continuous(low, high)``. Exposed as ``swmm_pilot.control``.
control = _ControlBuilder()
