"""Tests for orphan-free karaoke cue rebalancing and interval invariants."""

from __future__ import annotations

from caption_geometry_engine import (
    CaptionCue,
    WordToken,
    chunk_and_rebalance_words,
    load_config,
    rebalance_cues,
    validate_cue_invariants,
)


def test_rebalance_merges_single_word_orphan_flash() -> None:
    cfg = load_config("default")
    cues = [
        CaptionCue(
            cue_id=1,
            words=(WordToken("Hold", 0.0, 0.3), WordToken("steady", 0.3, 0.7)),
            start=0.0,
            end=0.7,
        ),
        CaptionCue(
            cue_id=2,
            words=(WordToken("now.", 0.75, 0.9),),
            start=0.75,
            end=0.9,
        ),
    ]
    report = rebalance_cues(cues, cfg)
    assert report.orphans_before == 1
    assert report.orphans_after == 0
    assert report.invariants_ok is True
    assert len(report.cues) == 1
    assert report.cues[0].text == "Hold steady now."
    assert report.cues[0].word_count == 3


def test_rebalance_steals_when_merge_exceeds_max_words() -> None:
    cfg = load_config("vertical_short")  # max_words=5, min_words=2
    cues = [
        CaptionCue(
            cue_id=1,
            words=(
                WordToken("one", 0.0, 0.2),
                WordToken("two", 0.2, 0.4),
                WordToken("three", 0.4, 0.6),
                WordToken("four", 0.6, 0.8),
                WordToken("five", 0.8, 1.0),
            ),
            start=0.0,
            end=1.0,
        ),
        CaptionCue(
            cue_id=2,
            words=(WordToken("six", 1.1, 1.3),),
            start=1.1,
            end=1.3,
        ),
    ]
    report = rebalance_cues(cues, cfg)
    assert report.orphans_before == 1
    assert report.orphans_after == 0
    assert report.invariants_ok is True
    assert "steal_left" in report.operations
    assert [c.word_count for c in report.cues] == [4, 2]
    assert report.cues[0].end < report.cues[1].start


def test_rebalance_steals_from_right_for_leading_orphan() -> None:
    cfg = load_config("vertical_short")
    cues = [
        CaptionCue(
            cue_id=1,
            words=(WordToken("Look", 0.0, 0.2),),
            start=0.0,
            end=0.2,
        ),
        CaptionCue(
            cue_id=2,
            words=(
                WordToken("at", 0.25, 0.4),
                WordToken("this", 0.4, 0.6),
                WordToken("clean", 0.6, 0.8),
                WordToken("frame", 0.8, 1.0),
                WordToken("alignment", 1.0, 1.25),
            ),
            start=0.25,
            end=1.25,
        ),
    ]
    report = rebalance_cues(cues, cfg)
    assert report.orphans_after == 0
    assert report.invariants_ok is True
    assert "steal_right" in report.operations
    assert report.cues[0].word_count == 2
    assert report.cues[1].word_count == 4


def test_rebalance_shrinks_overlapping_cues_across_speakers() -> None:
    cfg = load_config("default")
    cues = [
        CaptionCue(
            cue_id=1,
            words=(WordToken("Stop!", 0.0, 1.2, speaker="A"),),
            start=0.0,
            end=1.2,
            speaker="A",
        ),
        CaptionCue(
            cue_id=2,
            words=(WordToken("Wait.", 0.8, 1.5, speaker="B"),),
            start=0.8,
            end=1.5,
            speaker="B",
        ),
    ]
    report = rebalance_cues(cues, cfg)
    assert len(report.cues) == 2
    assert "shrink_overlap" in report.operations
    assert report.cues[0].end + cfg.param("min_cue_gap_sec") <= report.cues[1].start
    assert validate_cue_invariants(report.cues, cfg) == []


def test_chunk_and_rebalance_splits_oversized_and_expands_short() -> None:
    cfg = load_config("default")
    words = [
        WordToken(f"word{i}", i * 0.15, i * 0.15 + 0.12)
        for i in range(10)
    ]
    report = chunk_and_rebalance_words(words, cfg)
    assert report.invariants_ok is True
    assert report.orphans_after == 0
    for idx in range(1, len(report.cues)):
        assert report.cues[idx - 1].end < report.cues[idx].start


def test_rebalance_expands_isolated_single_word_cue() -> None:
    cfg = load_config("strict_accessibility")
    cues = [
        CaptionCue(
            cue_id=1,
            words=(WordToken("Ready.", 0.5, 0.65),),
            start=0.5,
            end=0.65,
        )
    ]
    report = rebalance_cues(cues, cfg)
    assert report.invariants_ok is True
    assert report.cues[0].duration >= cfg.param("min_cue_duration_sec") - 0.01
    assert any(op.startswith("expand_") for op in report.operations)
