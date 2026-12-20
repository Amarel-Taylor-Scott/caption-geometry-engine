"""Tests for monotonic sliding-window fuzzy HUD word anchoring."""

from __future__ import annotations

from caption_geometry_engine import HudLabel, WordToken, anchor_hud_labels, load_config


def test_hud_anchor_exact_and_fuzzy_strictly_monotonic() -> None:
    words = [
        WordToken("First", 0.0, 0.3),
        WordToken("we", 0.3, 0.5),
        WordToken("open", 0.5, 0.8),
        WordToken("signal", 0.8, 1.2),
        WordToken("alpha", 1.2, 1.6),
        WordToken("then", 1.8, 2.0),
        WordToken("compare", 2.0, 2.4),
        WordToken("metric", 2.4, 2.8),
        WordToken("drift", 2.8, 3.2),
        WordToken("and", 3.4, 3.6),
        WordToken("wrap", 3.6, 4.0),
        WordToken("summary", 4.0, 4.5),
    ]
    labels = [
        HudLabel("h1", "signal alpha", default_start=0.0),
        HudLabel("h2", "metrik drift", default_start=1.5),
        HudLabel("h3", "wrap summary", default_start=3.0),
    ]
    res = anchor_hud_labels(labels, words, total_duration_sec=5.0)
    assert res.monotonic is True
    assert res.matched_count == 3
    assert res.fallback_count == 0
    assert res.events[0].start == 0.8
    assert res.events[1].start == 2.4
    assert res.events[1].method == "fuzzy_window"
    assert res.events[2].start == 3.6
    assert res.events[2].end == 5.0


def test_hud_anchor_handles_repeated_phrase_forward_only() -> None:
    words = [
        WordToken("step", 0.0, 0.3),
        WordToken("one", 0.3, 0.6),
        WordToken("check", 0.7, 1.0),
        WordToken("done", 1.1, 1.4),
        WordToken("step", 2.0, 2.3),
        WordToken("one", 2.3, 2.6),
        WordToken("again", 2.7, 3.0),
    ]
    labels = [
        HudLabel("first", "step one", default_start=0.0),
        HudLabel("second", "step one", default_start=1.0),
    ]
    res = anchor_hud_labels(labels, words)
    assert res.monotonic is True
    assert res.events[0].start == 0.0
    assert res.events[1].start == 2.0
    assert res.events[0].matched_index < res.events[1].matched_index


def test_hud_anchor_unmatched_falls_back_monotonically() -> None:
    cfg = load_config("strict_accessibility")
    words = [
        WordToken("intro", 0.0, 0.4),
        WordToken("body", 0.5, 0.9),
    ]
    labels = [
        HudLabel("a", "intro", default_start=0.0),
        HudLabel("b", "completely unrelated phrase", default_start=0.2),
    ]
    res = anchor_hud_labels(labels, words, config=cfg, total_duration_sec=2.0)
    assert res.monotonic is True
    assert res.matched_count == 1
    assert res.fallback_count == 1
    assert res.events[1].method == "fallback_default"
    assert res.events[1].start > res.events[0].start
