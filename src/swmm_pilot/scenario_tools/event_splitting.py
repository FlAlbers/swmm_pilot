"""Generic event split strategies for holdout and cross-validation workflows."""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Generic, Sequence, TypeVar


T = TypeVar("T")


@dataclass(frozen=True)
class EventSplitBuckets(Generic[T]):
    """Generic train/validation/test buckets for one filtered event collection."""

    train: tuple[T, ...] = ()
    validation: tuple[T, ...] = ()
    test: tuple[T, ...] = ()

    def resolve_two_way_holdout(self) -> tuple[tuple[T, ...], str]:
        """Return the single holdout bucket consumed by a train/eval workflow."""
        if self.validation and self.test:
            raise ValueError(
                "A two-way split can consume either validation or test events, not both."
            )
        if self.validation:
            return self.validation, "validation"
        if self.test:
            return self.test, "test"
        return (), "none"


@dataclass(frozen=True)
class EventCrossValidationFold(Generic[T]):
    """One train/validation fold over a generic event collection."""

    fold_index: int
    train: tuple[T, ...]
    validation: tuple[T, ...]


def split_event_buckets(
    items: Sequence[T],
    *,
    validation_fraction: float = 0.0,
    test_fraction: float = 0.0,
    split_seed: int = 42,
) -> EventSplitBuckets[T]:
    """Split one sequence into train, validation, and test buckets."""
    if not items:
        return EventSplitBuckets()
    validation_fraction = float(validation_fraction)
    test_fraction = float(test_fraction)
    if validation_fraction < 0.0:
        raise ValueError("validation_fraction must be >= 0.0")
    if test_fraction < 0.0:
        raise ValueError("test_fraction must be >= 0.0")
    if validation_fraction + test_fraction >= 1.0:
        raise ValueError(
            "validation_fraction + test_fraction must be < 1.0 to leave at least "
            "one training event."
        )
    if len(items) == 1 or (validation_fraction <= 0.0 and test_fraction <= 0.0):
        return EventSplitBuckets(train=tuple(items))

    shuffled_items = list(items)
    random.Random(split_seed).shuffle(shuffled_items)
    total_count = len(items)
    validation_count = int(total_count * validation_fraction)
    test_count = int(total_count * test_fraction)
    if validation_fraction > 0.0:
        validation_count = max(1, validation_count)
    if test_fraction > 0.0:
        test_count = max(1, test_count)
    max_holdout_count = total_count - 1
    while validation_count + test_count > max_holdout_count:
        if test_count >= validation_count and test_count > 0:
            test_count -= 1
            continue
        if validation_count > 0:
            validation_count -= 1
            continue
        break
    train_count = total_count - validation_count - test_count
    validation_end = train_count + validation_count
    return EventSplitBuckets(
        train=tuple(shuffled_items[:train_count]),
        validation=tuple(shuffled_items[train_count:validation_end]),
        test=tuple(shuffled_items[validation_end:]),
    )


def build_k_fold_event_splits(
    items: Sequence[T],
    *,
    num_folds: int,
    split_seed: int = 42,
) -> tuple[EventCrossValidationFold[T], ...]:
    """Build k-fold train/validation splits over one sequence."""
    if not items:
        return ()
    fold_count = int(num_folds)
    if fold_count < 2:
        raise ValueError("num_folds must be at least 2")
    if fold_count > len(items):
        raise ValueError(
            "num_folds must be <= the number of selected events so every fold has "
            "at least one validation event."
        )
    shuffled_items = list(items)
    random.Random(split_seed).shuffle(shuffled_items)
    base_fold_size, remainder = divmod(len(shuffled_items), fold_count)
    folds: list[EventCrossValidationFold[T]] = []
    start_index = 0
    for fold_index in range(fold_count):
        fold_size = base_fold_size + (1 if fold_index < remainder else 0)
        end_index = start_index + fold_size
        validation_items = tuple(shuffled_items[start_index:end_index])
        train_items = tuple(shuffled_items[:start_index] + shuffled_items[end_index:])
        folds.append(
            EventCrossValidationFold(
                fold_index=fold_index,
                train=train_items,
                validation=validation_items,
            )
        )
        start_index = end_index
    return tuple(folds)


__all__ = [
    "EventCrossValidationFold",
    "EventSplitBuckets",
    "build_k_fold_event_splits",
    "split_event_buckets",
]
