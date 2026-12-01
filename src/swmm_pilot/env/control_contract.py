"""Shared control-spec contracts and action-space helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal, Optional, Sequence, TypeAlias

import numpy as np
from gymnasium import spaces


VALID_ACTION_MODES = {"continuous", "binary", "discrete"}
VALID_ACTION_ENCODINGS = {"per_target", "joint_discrete"}

AssetType: TypeAlias = Literal["conduit", "pump", "orifice", "weir", "outlet"]
ControlField: TypeAlias = Literal["status", "setting"]

CONTROL_TARGET_KIND_METADATA: dict[tuple[str, str], dict[str, Any]] = {
    ("conduit", "status"): {
        "semantic_definition": "Discrete conduit status encoded as CLOSED/OPEN and applied via target_setting-compatible 0/1 values.",
        "default_bounds": (0.0, 1.0),
        "allowed_values": ["CLOSED", "OPEN"],
    },
    ("pump", "status"): {
        "semantic_definition": "Discrete pump status encoded as OFF/ON and applied via target_setting-compatible 0/1 values.",
        "default_bounds": (0.0, 1.0),
        "allowed_values": ["OFF", "ON"],
    },
    ("pump", "setting"): {
        "semantic_definition": "Pump setting native field. For most pump types this acts as a flow multiplier; for Type 5 pumps it is a relative speed setting.",
        "default_bounds": (0.0, None),
        "allowed_values": None,
    },
    ("orifice", "setting"): {
        "semantic_definition": "Fractional orifice opening.",
        "default_bounds": (0.0, 1.0),
        "allowed_values": None,
    },
    ("weir", "setting"): {
        "semantic_definition": "Fractional remaining freeboard relative to the original crest geometry.",
        "default_bounds": (0.0, 1.0),
        "allowed_values": None,
    },
    ("outlet", "setting"): {
        "semantic_definition": "Outlet setting via the current runtime target_setting hook.",
        "default_bounds": (0.0, 1.0),
        "allowed_values": None,
    },
}


@dataclass(frozen=True)
class ControlSpec:
    """Structured control definition for one controllable SWMM asset."""

    asset_type: AssetType
    target_name: str
    control_field: ControlField
    action_mode: str = "continuous"
    bounds: Optional[tuple[Optional[float], Optional[float]]] = None
    discrete_values: Optional[tuple[float, ...]] = None
    label: Optional[str] = None

    def canonical_kind(self) -> tuple[str, str]:
        """Return the target-kind key used for metadata lookup."""
        return (self.asset_type, self.control_field)

    def resolved_label(self) -> str:
        """Return a stable human-readable label for logs and reset metadata."""
        return self.label or f"{self.asset_type}:{self.target_name}:{self.control_field}"

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly representation for reset info payloads."""
        return asdict(self)


def resolve_control_specs(
    control_specs: Sequence[ControlSpec],
    *,
    discrete_steps: int,
) -> list[ControlSpec]:
    """Resolve and validate the canonical control-spec list."""
    if not control_specs:
        return []
    return [
        validate_control_spec(spec, discrete_steps=discrete_steps)
        for spec in control_specs
    ]


def validate_control_spec(
    spec: ControlSpec,
    *,
    discrete_steps: int,
) -> ControlSpec:
    """Validate one control spec and normalize tuple fields."""
    if spec.canonical_kind() not in CONTROL_TARGET_KIND_METADATA:
        raise ValueError(
            f"Unsupported control kind: {spec.asset_type}.{spec.control_field}"
        )
    if spec.action_mode not in VALID_ACTION_MODES:
        raise ValueError("control spec action_mode must be continuous/binary/discrete.")
    bounds = spec.bounds
    if bounds is None:
        bounds = CONTROL_TARGET_KIND_METADATA[spec.canonical_kind()]["default_bounds"]
    normalized_discrete_values = (
        tuple(float(value) for value in spec.discrete_values)
        if spec.discrete_values is not None
        else None
    )
    if spec.action_mode == "discrete":
        if normalized_discrete_values is None:
            if discrete_steps < 2:
                raise ValueError("discrete_steps must be >= 2.")
            low, high = bounds if bounds is not None else (None, None)
            if low is None or high is None:
                raise ValueError(
                    "Discrete control specs require explicit discrete_values or finite bounds."
                )
            normalized_discrete_values = tuple(
                float(value)
                for value in np.linspace(low, high, num=discrete_steps, dtype=np.float32)
            )
        if len(normalized_discrete_values) < 2:
            raise ValueError("Discrete control specs require at least two discrete values.")
    if spec.action_mode == "binary":
        if normalized_discrete_values is None:
            low, high = bounds if bounds is not None else (None, None)
            if low is None or high is None:
                raise ValueError(
                    "Binary control specs require explicit discrete_values or finite bounds."
                )
            normalized_discrete_values = (float(low), float(high))
        if len(normalized_discrete_values) != 2:
            raise ValueError("Binary control specs require exactly two discrete values.")
    return ControlSpec(
        asset_type=spec.asset_type,
        target_name=spec.target_name,
        control_field=spec.control_field,
        action_mode=spec.action_mode,
        bounds=bounds,
        discrete_values=normalized_discrete_values,
        label=spec.label,
    )


def derive_action_mode(control_specs: Sequence[ControlSpec]) -> str:
    """Return a coarse action-mode family derived from control specs."""
    modes = {spec.action_mode for spec in control_specs}
    if len(modes) == 1:
        return next(iter(modes))
    return "mixed"


def space_bound(value: Optional[float], default: float) -> float:
    """Convert an optional scalar bound into a Box-compatible float."""
    return float(value) if value is not None else float(default)


def build_single_action_space(spec: ControlSpec):
    """Build the gym action space for one control spec."""
    if spec.action_mode == "continuous":
        low, high = spec.bounds if spec.bounds is not None else (0.0, 1.0)
        return spaces.Box(
            low=space_bound(low, -np.inf),
            high=space_bound(high, np.inf),
            shape=(),
            dtype=np.float32,
        )
    if spec.action_mode == "binary":
        return spaces.MultiBinary(1)
    assert spec.discrete_values is not None
    return spaces.Discrete(len(spec.discrete_values))


def _discrete_cardinalities(control_specs: Sequence[ControlSpec]) -> list[int]:
    """Return per-target cardinalities for discrete-compatible controls."""
    cardinalities: list[int] = []
    for spec in control_specs:
        if spec.action_mode not in {"binary", "discrete"}:
            raise ValueError(
                "joint_discrete action encoding requires only binary/discrete controls."
            )
        cardinality = len(spec.discrete_values or ())
        if cardinality < 2:
            raise ValueError(
                "joint_discrete action encoding requires resolved discrete values."
            )
        cardinalities.append(cardinality)
    return cardinalities


def _joint_discrete_size(control_specs: Sequence[ControlSpec]) -> int:
    """Return the number of joint categorical actions."""
    size = 1
    for cardinality in _discrete_cardinalities(control_specs):
        size *= int(cardinality)
    return int(size)


def decode_joint_discrete_indices(
    action: Any,
    *,
    control_specs: Sequence[ControlSpec],
) -> list[int]:
    """Decode one joint discrete action index into per-target action indices."""
    cardinalities = _discrete_cardinalities(control_specs)
    joint_size = _joint_discrete_size(control_specs)
    joint_index = int(np.asarray(action))
    joint_index = int(np.clip(joint_index, 0, joint_size - 1))
    indices: list[int] = []
    remainder = joint_index
    for cardinality in cardinalities:
        indices.append(int(remainder % cardinality))
        remainder //= cardinality
    return indices


def build_action_space(
    control_specs: Sequence[ControlSpec],
    *,
    action_encoding: str = "per_target",
):
    """Build an action space from a canonical control-spec sequence."""
    if action_encoding not in VALID_ACTION_ENCODINGS:
        raise ValueError(
            f"Unsupported action_encoding {action_encoding!r}. "
            f"Expected one of {sorted(VALID_ACTION_ENCODINGS)}."
        )
    if action_encoding == "joint_discrete":
        return spaces.Discrete(_joint_discrete_size(control_specs))

    env_action_mode = derive_action_mode(control_specs)
    if env_action_mode == "continuous":
        lows = [
            space_bound(spec.bounds[0] if spec.bounds is not None else None, -np.inf)
            for spec in control_specs
        ]
        highs = [
            space_bound(spec.bounds[1] if spec.bounds is not None else None, np.inf)
            for spec in control_specs
        ]
        return spaces.Box(
            low=np.asarray(lows, dtype=np.float32),
            high=np.asarray(highs, dtype=np.float32),
            shape=(len(control_specs),),
        )
    if env_action_mode == "binary":
        return spaces.MultiBinary(len(control_specs))
    if env_action_mode == "discrete":
        return spaces.MultiDiscrete(
            [len(spec.discrete_values or ()) for spec in control_specs]
        )
    return spaces.Tuple([build_single_action_space(spec) for spec in control_specs])


def decode_action(
    action: Any,
    *,
    control_specs: Sequence[ControlSpec],
    action_space,
    action_encoding: str = "per_target",
) -> np.ndarray:
    """Decode an env action into target-order control values for SWMM."""
    if action_encoding not in VALID_ACTION_ENCODINGS:
        raise ValueError(
            f"Unsupported action_encoding {action_encoding!r}. "
            f"Expected one of {sorted(VALID_ACTION_ENCODINGS)}."
        )
    if action_encoding == "joint_discrete":
        action_indices = decode_joint_discrete_indices(
            action,
            control_specs=control_specs,
        )
        return np.asarray(
            [
                decode_action_value(spec, value)
                for spec, value in zip(control_specs, action_indices)
            ],
            dtype=np.float32,
        )

    env_action_mode = derive_action_mode(control_specs)
    if env_action_mode == "mixed":
        if not isinstance(action, (list, tuple)) or len(action) != len(control_specs):
            raise ValueError("Mixed mode expects a list/tuple per control spec.")
        decoded = [
            decode_action_value(spec, value)
            for spec, value in zip(control_specs, action)
        ]
        return np.asarray(decoded, dtype=np.float32)

    action_arr = np.asarray(action)
    if action_arr.shape != action_space.shape:
        raise ValueError(
            f"Action shape {action_arr.shape} does not match {action_space.shape}."
        )
    if env_action_mode in {"binary", "discrete"}:
        action_arr = action_arr.astype(np.int64)
    return np.asarray(
        [
            decode_action_value(spec, value)
            for spec, value in zip(control_specs, action_arr.tolist())
        ],
        dtype=np.float32,
    )


def decode_action_value(spec: ControlSpec, value: Any) -> float:
    """Decode one env action entry into the control value applied to a target."""
    if spec.action_mode == "continuous":
        raw = float(np.asarray(value, dtype=np.float32))
        low, high = spec.bounds if spec.bounds is not None else (None, None)
        if low is not None:
            raw = max(float(low), raw)
        if high is not None:
            raw = min(float(high), raw)
        return raw
    if spec.action_mode == "binary":
        assert spec.discrete_values is not None
        idx = int(np.clip(int(np.asarray(value)), 0, 1))
        return float(spec.discrete_values[idx])
    assert spec.discrete_values is not None
    idx = int(np.asarray(value))
    max_idx = len(spec.discrete_values) - 1
    idx = int(np.clip(idx, 0, max_idx))
    return float(spec.discrete_values[idx])
