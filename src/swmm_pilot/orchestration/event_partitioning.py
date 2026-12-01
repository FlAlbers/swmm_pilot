"""Event ordering and partition selection for run orchestration."""

from __future__ import annotations

from typing import Sequence

from .orchestration_models import EventSpec


def order_events_stably(events: Sequence[EventSpec]) -> list[EventSpec]:
    """Return events in a stable order for deterministic partitioning."""
    return sorted(events, key=lambda event: (event.event_id, str(event.base_input_file)))


def select_partition(
    events: Sequence[EventSpec],
    partition_index: int,
    num_partitions: int,
) -> list[EventSpec]:
    """Return the ordered event subset owned by one partition."""
    if num_partitions < 1:
        raise ValueError("num_partitions must be at least 1")
    if partition_index < 0:
        raise ValueError("partition_index must be at least 0")
    if partition_index >= num_partitions:
        raise ValueError("partition_index must be less than num_partitions")

    ordered = order_events_stably(events)
    return list(ordered[partition_index::num_partitions])
