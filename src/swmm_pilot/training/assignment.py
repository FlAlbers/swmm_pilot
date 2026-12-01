"""Worker assignment helpers for distributed training backends."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from .specs import WorkerAssignment


def assign_partitions_to_workers(
    num_partitions: int,
    num_workers: int,
    *,
    event_ids_by_partition: Mapping[int, Sequence[str]] | None = None,
) -> list[WorkerAssignment]:
    """Assign partition indices to rollout workers by deterministic stride."""
    if num_partitions <= 0:
        raise ValueError("num_partitions must be >= 1")
    if num_workers <= 0:
        raise ValueError("num_workers must be >= 1")

    buckets: list[list[int]] = [[] for _ in range(num_workers)]
    for partition_index in range(num_partitions):
        buckets[partition_index % num_workers].append(partition_index)

    assignments: list[WorkerAssignment] = []
    for worker_index, partition_indices in enumerate(buckets):
        owned_event_ids: list[str] = []
        if event_ids_by_partition:
            for partition_index in partition_indices:
                owned_event_ids.extend(str(event_id) for event_id in event_ids_by_partition.get(partition_index, ()))
        assignments.append(
            WorkerAssignment(
                worker_index=worker_index,
                owned_partition_indices=tuple(partition_indices),
                owned_event_ids=tuple(owned_event_ids),
            )
        )
    return assignments


def build_worker_event_plan(
    *,
    num_partitions: int,
    num_workers: int,
    partition_event_configs: Mapping[int, Sequence[Mapping[str, Any]]],
    worker_index_offset: int = 0,
) -> dict[int, dict[str, Any]]:
    """Build one worker-indexed SWMM event plan from partition ownership."""
    assignments = assign_partitions_to_workers(
        num_partitions=num_partitions,
        num_workers=num_workers,
    )
    worker_plan: dict[int, dict[str, Any]] = {}
    for assignment in assignments:
        event_map: dict[str, dict[str, Any]] = {}
        event_order: list[str] = []
        for partition_index in assignment.owned_partition_indices:
            for raw_cfg in partition_event_configs.get(partition_index, ()):
                event_id = str(raw_cfg["event_id"])
                event_map[event_id] = {
                    str(key): value
                    for key, value in raw_cfg.items()
                    if key != "event_id"
                }
                event_order.append(event_id)
        worker_plan[assignment.worker_index + int(worker_index_offset)] = {
            "owned_partition_indices": list(assignment.owned_partition_indices),
            "owned_event_ids": list(event_order),
            "event_map": event_map,
            "event_order": event_order,
        }
    return worker_plan
