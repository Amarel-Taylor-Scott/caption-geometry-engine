"""Tests for exact-script proportional alignment and punctuation fallback ladder."""

from __future__ import annotations

from caption_geometry_engine import (
    AsrWord,
    align_script_to_asr,
    fallback_punct_weighted_align,
    load_config,
)


def test_align_preserves_exact_script_across_asr_merge_and_split() -> None:
    script = "Co-op teams re-enter ice cream labs!"
    asr = [
        AsrWord("co", 0.0, 0.2, 0.95),
        AsrWord("op", 0.2, 0.4, 0.92),
        AsrWord("teams", 0.45, 0.8, 0.99),
        AsrWord("reenter", 0.85, 1.35, 0.90),
        AsrWord("icecream", 1.4, 2.0, 0.91),
        AsrWord("labs", 2.05, 2.5, 0.98),
    ]
    result = align_script_to_asr(script, asr)
    assert [w.text for w in result.words] == script.split()
    assert result.method == "asr_chunk_exact"
    assert result.asr_coverage_ratio == 1.0
    for idx in range(1, len(result.words)):
        assert result.words[idx - 1].end <= result.words[idx].start
        assert result.words[idx].end > result.words[idx].start


def test_align_handles_mismatched_asr_and_deleted_script_word() -> None:
    script = "Keep every exact symbol."
    asr_replace = [
        AsrWord("keep", 0.0, 0.3, 0.99),
        AsrWord("uh", 0.31, 0.4, 0.5),
        AsrWord("exact", 0.9, 1.3, 0.98),
        AsrWord("symbol", 1.35, 1.8, 0.97),
    ]
    res_replace = align_script_to_asr(script, asr_replace)
    assert [w.text for w in res_replace.words] == ["Keep", "every", "exact", "symbol."]
    assert res_replace.fallback_spans == 1
    assert res_replace.words[0].end <= res_replace.words[1].start <= res_replace.words[1].end <= res_replace.words[2].start

    asr_deleted = [
        AsrWord("keep", 0.0, 0.3, 0.99),
        AsrWord("exact", 0.9, 1.3, 0.98),
        AsrWord("symbol", 1.35, 1.8, 0.97),
    ]
    res_deleted = align_script_to_asr(script, asr_deleted)
    assert [w.text for w in res_deleted.words] == ["Keep", "every", "exact", "symbol."]
    every = res_deleted.words[1]
    assert every.source == "fallback_punct_weighted"
    assert res_deleted.words[0].end <= every.start <= every.end <= res_deleted.words[2].start


def test_align_gap_hold_and_breathing_room() -> None:
    cfg = load_config("default")
    script = "Alpha beta."
    asr = [
        AsrWord("alpha", 0.0, 0.4, 1.0),
        AsrWord("beta", 0.52, 0.9, 1.0),
    ]
    result = align_script_to_asr(script, asr, config=cfg)
    gap = result.words[1].start - result.words[0].end
    assert gap >= cfg.param("breathing_room_sec") - 0.002
    assert result.words[0].end > 0.4


def test_fallback_ladder_weights_punctuation_heavier() -> None:
    res = fallback_punct_weighted_align("Wait! Go now.", start_sec=0.0, end_sec=3.0)
    assert res.method == "fallback_punct_weighted"
    assert len(res.words) == 3
    dur_wait = res.words[0].end - res.words[0].start
    dur_go = res.words[1].end - res.words[1].start
    assert dur_wait > dur_go
    assert res.words[0].start == 0.0
    assert res.words[-1].end == 3.0


def test_align_without_asr_invokes_fallback_ladder() -> None:
    res = align_script_to_asr("Zero timestamps, still aligned.", [], span_start=1.0, span_end=5.0)
    assert res.method == "fallback_punct_weighted"
    assert res.asr_coverage_ratio == 0.0
    assert res.fallback_spans == 1
    assert res.words[0].start == 1.0
    assert res.words[-1].end == 5.0


def test_fallback_uniform_for_non_alnum_tokens() -> None:
    res = fallback_punct_weighted_align("... ---", start_sec=0.0, end_sec=1.0)
    assert res.method == "fallback_uniform"
    assert len(res.words) == 2
