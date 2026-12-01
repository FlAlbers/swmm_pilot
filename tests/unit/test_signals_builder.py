from __future__ import annotations

"""Unit tests for Python-side signal builder ergonomics."""

from swmm_pilot import signal


def test_signal_builder_emits_canonical_refs() -> None:
    assert str(signal.node("T1").depth) == "node.T1.depth"
    assert str(signal.link("V2").flow) == "link.V2.flow"
    assert str(signal.link("V2").pollut_quality("TSS")) == "link.V2.pollut_quality.TSS"
    assert str(signal.system().routing_stats("flooding")) == "system.routing_stats.flooding"
    assert str(signal.system().episode_elapsed_fraction) == "system.episode_elapsed_fraction"


def test_signal_builder_creates_normalized_signal_specs() -> None:
    spec = signal.node("T1").depth.normalized(
        scale=5.0,
        center=1.0,
        clip=(0.0, 2.0),
        label="T1_depth_fraction",
    )

    assert spec.source == "node.T1.depth"
    assert spec.scale == 5.0
    assert spec.center == 1.0
    assert spec.clip == (0.0, 2.0)
    assert str(spec) == "T1_depth_fraction"
