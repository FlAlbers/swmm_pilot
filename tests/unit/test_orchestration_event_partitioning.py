from __future__ import annotations

"""Unit tests for run-event ordering and partition selection.

These tests cover deterministic event ordering and the stride-based partition
selection rule used by the run orchestrator.
"""

from pathlib import Path

import pytest

from swmm_pilot.orchestration import EventSpec, order_events_stably, select_partition


def test_order_events_stably_sorts_by_event_id_then_path() -> None:
    # Stable ordering should sort first by event id and then by input path.
    events = [
        EventSpec(event_id="b", base_input_file=Path("b_second.inp")),
        EventSpec(event_id="a", base_input_file=Path("z_first.inp")),
        EventSpec(event_id="b", base_input_file=Path("a_first.inp")),
    ]

    ordered = order_events_stably(events)

    assert [event.event_id for event in ordered] == ["a", "b", "b"]
    assert [str(event.base_input_file) for event in ordered] == ["z_first.inp", "a_first.inp", "b_second.inp"]


def test_select_partition_returns_deterministic_stride_subset() -> None:
    # Partition selection should use deterministic striding across the ordered events.
    events = [
        EventSpec(event_id=f"e{idx}", base_input_file=Path(f"event_{idx}.inp"))
        for idx in range(6)
    ]

    selected = select_partition(events, partition_index=1, num_partitions=3)

    assert [event.event_id for event in selected] == ["e1", "e4"]


def test_select_partition_allows_empty_partition() -> None:
    # Sparse partitions should be allowed to resolve to an empty event subset.
    events = [EventSpec(event_id="only", base_input_file=Path("only.inp"))]

    selected = select_partition(events, partition_index=2, num_partitions=3)

    assert selected == []


@pytest.mark.parametrize(
    ("partition_index", "num_partitions"),
    [
        # Reject negative partition indices.
        (-1, 1),
        # Reject missing partition counts.
        (0, 0),
        # Reject indices that fall outside the partition range.
        (2, 2),
    ],
)
def test_select_partition_rejects_invalid_partition_args(partition_index: int, num_partitions: int) -> None:
    # Invalid partition arguments should fail fast instead of silently clipping.
    events = [EventSpec(event_id="only", base_input_file=Path("only.inp"))]

    with pytest.raises(ValueError):
        select_partition(events, partition_index=partition_index, num_partitions=num_partitions)

