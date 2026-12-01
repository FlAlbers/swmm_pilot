"""Unit tests for generic event split strategies."""

from __future__ import annotations

from swmm_pilot.scenario_tools import (
    EventCrossValidationFold,
    EventSplitBuckets,
    build_k_fold_event_splits,
    split_event_buckets,
)


def test_split_event_buckets_supports_train_validation_test() -> None:
    split = split_event_buckets(
        ("a", "b", "c", "d"),
        validation_fraction=0.25,
        test_fraction=0.25,
        split_seed=7,
    )

    assert isinstance(split, EventSplitBuckets)
    assert len(split.train) == 2
    assert len(split.validation) == 1
    assert len(split.test) == 1
    assert set(split.train) | set(split.validation) | set(split.test) == {
        "a",
        "b",
        "c",
        "d",
    }


def test_split_event_buckets_resolve_two_way_holdout_supports_test_only() -> None:
    split = split_event_buckets(
        ("a", "b", "c", "d"),
        test_fraction=0.25,
        split_seed=7,
    )

    holdout_items, holdout_name = split.resolve_two_way_holdout()

    assert holdout_name == "test"
    assert holdout_items == split.test
    assert not split.validation


def test_build_k_fold_event_splits_partitions_validation_once() -> None:
    folds = build_k_fold_event_splits(
        ("a", "b", "c", "d", "e"),
        num_folds=3,
        split_seed=5,
    )

    assert len(folds) == 3
    assert all(isinstance(fold, EventCrossValidationFold) for fold in folds)
    all_validation_items: set[str] = set()
    for expected_index, fold in enumerate(folds):
        assert fold.fold_index == expected_index
        assert fold.validation
        assert set(fold.train).isdisjoint(set(fold.validation))
        assert set(fold.train) | set(fold.validation) == {"a", "b", "c", "d", "e"}
        all_validation_items.update(fold.validation)
    assert all_validation_items == {"a", "b", "c", "d", "e"}
