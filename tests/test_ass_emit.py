"""Tests for ASS/SRT emission, zero-redraw progress bar, safe band, and FFmpeg escaping."""

from __future__ import annotations

import pytest

from caption_geometry_engine import (
    CaptionCue,
    GeometryError,
    SafeCaptionBand,
    WordToken,
    build_ffmpeg_ass_filter,
    emit_ass,
    emit_progress_bar_events,
    emit_srt,
    escape_ass_text,
    escape_ffmpeg_filter_value,
    load_config,
    validate_safe_band,
)


def _sample_cues() -> tuple[CaptionCue, ...]:
    return (
        CaptionCue(
            cue_id=1,
            words=(WordToken("Hello", 0.0, 0.4), WordToken("world!", 0.45, 0.95)),
            start=0.0,
            end=0.95,
        ),
        CaptionCue(
            cue_id=2,
            words=(WordToken("Stay", 1.0, 1.3), WordToken("inside.", 1.35, 2.0)),
            start=1.0,
            end=2.0,
        ),
    )


def test_zero_redraw_progress_bar_emits_two_vector_events() -> None:
    cfg = load_config("default")
    track_ev, fill_ev = emit_progress_bar_events(duration_sec=12.5, play_res_x=1080, play_res_y=1920, config=cfg)
    assert track_ev.startswith("Dialogue: ")
    assert fill_ev.startswith("Dialogue: ")
    assert "\\an7\\pos(" in track_ev
    assert "\\p1" in track_ev
    assert "\\an7\\pos(" in fill_ev
    assert "\\clip(" in fill_ev
    assert "\\t(0,12500,\\clip(" in fill_ev
    assert "\\p1" in fill_ev


def test_ffmpeg_filter_escaper_handles_nested_levels() -> None:
    raw = r"C:\dir:sub\it's,fine[0];ok"
    lvl1 = escape_ffmpeg_filter_value(raw, nest_level=1, quote_escape_mode="backslash", escape_graph_delimiters=True)
    assert "\\\\" in lvl1
    assert "\\:" in lvl1
    assert "\\'" in lvl1
    assert "\\," in lvl1
    assert "\\;" in lvl1
    assert "\\[" in lvl1 and "\\]" in lvl1

    lvl1_fg = escape_ffmpeg_filter_value("a:b'c\\d", nest_level=1, quote_escape_mode="filtergraph")
    assert "\\:" in lvl1_fg
    assert "'\\''" in lvl1_fg
    assert "\\\\" in lvl1_fg

    lvl2 = escape_ffmpeg_filter_value("a:b", nest_level=2, quote_escape_mode="backslash")
    assert lvl2 == r"a\\\:b"

    filt = build_ffmpeg_ass_filter("/tmp/sub:1/it's.ass", fonts_dir="/tmp/fonts:a")
    assert filt.startswith("ass='")
    assert "fontsdir='" in filt
    assert "\\:" in filt


def test_safe_caption_band_validation_and_ass_margins() -> None:
    cfg = load_config("default")
    bad = SafeCaptionBand(left_ratio=0.0, top_ratio=0.5, right_ratio=1.0, bottom_ratio=0.95)
    errors = validate_safe_band(bad, cfg, subject_band=SafeCaptionBand(0.1, 0.2, 0.9, 0.65))
    assert len(errors) >= 3
    with pytest.raises(GeometryError):
        emit_ass(_sample_cues(), config=cfg, band=bad)

    good = SafeCaptionBand(left_ratio=0.1, top_ratio=0.8, right_ratio=0.9, bottom_ratio=0.92)
    ass = emit_ass(
        _sample_cues(),
        config=cfg,
        play_res_x=1080,
        play_res_y=1920,
        band=good,
        include_progress_bar=True,
        karaoke=True,
    )
    assert "PlayResX: 1080" in ass
    assert "PlayResY: 1920" in ass
    assert ",108,108,154,1" in ass
    assert "\\k40" in ass
    dialogue_lines = [line for line in ass.splitlines() if line.startswith("Dialogue: ")]
    assert len(dialogue_lines) == 4  # 2 cues + 2 zero-redraw progress bar events


def test_srt_and_ass_escaping() -> None:
    cues = (
        CaptionCue(
            cue_id=1,
            words=(WordToken("{tag}\\x", 0.0, 1.5),),
            start=0.0,
            end=1.5,
        ),
    )
    assert escape_ass_text("{a}\\b\nc") == "\\{a\\}\\\\b\\Nc"
    srt = emit_srt(cues)
    assert "00:00:00,000 --> 00:00:01,500" in srt
    assert "{tag}\\x" in srt
