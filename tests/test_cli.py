"""End-to-end CLI tests for all caption-geometry-engine subcommands."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "caption_geometry_engine", *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_cli_rebalance_and_emit_ass(tmp_path: Path) -> None:
    words_file = tmp_path / "words.json"
    words_file.write_text(
        json.dumps(
            [
                {"text": "Keep", "start": 0.0, "end": 0.3},
                {"text": "captions", "start": 0.32, "end": 0.75},
                {"text": "balanced", "start": 0.8, "end": 1.25},
                {"text": "now.", "start": 1.3, "end": 1.5},
                {"text": "Yes!", "start": 1.55, "end": 1.7},
            ]
        ),
        encoding="utf-8",
    )
    reb = _run_cli("rebalance", "--input", str(words_file), "--format", "json")
    assert reb.returncode == 0, reb.stderr
    reb_data = json.loads(reb.stdout)
    assert reb_data["orphans_after"] == 0
    assert reb_data["invariants_ok"] is True

    ass_out = tmp_path / "out.ass"
    srt_out = tmp_path / "out.srt"
    em = _run_cli(
        "emit-ass",
        "--input",
        str(words_file),
        "--output",
        str(ass_out),
        "--srt-output",
        str(srt_out),
        "--progress-bar",
        "--karaoke",
        "--ffmpeg-filter",
    )
    assert em.returncode == 0, em.stderr
    assert ass_out.is_file() and srt_out.is_file()
    assert "\\t(0," in ass_out.read_text(encoding="utf-8")
    assert "ass='" in em.stdout


def test_cli_align_with_and_without_asr(tmp_path: Path) -> None:
    asr_file = tmp_path / "asr.json"
    asr_file.write_text(
        json.dumps(
            [
                {"word": "co", "start": 0.0, "end": 0.2},
                {"word": "op", "start": 0.2, "end": 0.4},
                {"word": "mode", "start": 0.45, "end": 0.9},
            ]
        ),
        encoding="utf-8",
    )
    aligned = _run_cli("align", "--script", "Co-op mode!", "--asr", str(asr_file), "--format", "json")
    assert aligned.returncode == 0, aligned.stderr
    payload = json.loads(aligned.stdout)
    assert [w["text"] for w in payload["words"]] == ["Co-op", "mode!"]

    fallback = _run_cli("align", "--script", "Fallback line, timed.", "--start", "0.5", "--end", "2.5")
    assert fallback.returncode == 0, fallback.stderr
    fb_data = json.loads(fallback.stdout)
    assert fb_data["method"] == "fallback_punct_weighted"


def test_cli_check_truncation_and_anchor_hud_and_grid_status(tmp_path: Path) -> None:
    text = "alpha bravo charlie delta echo foxtrot golf hotel india juliett kilo lima"
    trn = _run_cli("check-truncation", "--text", text, "--format", "json", "--fail-on-findings")
    assert trn.returncode == 1
    trn_data = json.loads(trn.stdout)
    assert trn_data["mid_word_count"] > 0

    clean = _run_cli("check-truncation", "--text", "short clean title", "--format", "text")
    assert clean.returncode == 0

    labels_file = tmp_path / "labels.json"
    words_file = tmp_path / "hud_words.json"
    labels_file.write_text(
        json.dumps([{"label_id": "c1", "cue_text": "opening hook", "default_start": 0.0}]),
        encoding="utf-8",
    )
    words_file.write_text(
        json.dumps(
            [
                {"text": "welcome", "start": 0.0, "end": 0.4},
                {"text": "opening", "start": 0.5, "end": 0.9},
                {"text": "hook", "start": 0.9, "end": 1.3},
            ]
        ),
        encoding="utf-8",
    )
    hud = _run_cli(
        "anchor-hud",
        "--labels",
        str(labels_file),
        "--words",
        str(words_file),
        "--format",
        "json",
    )
    assert hud.returncode == 0, hud.stderr
    hud_data = json.loads(hud.stdout)
    assert hud_data["monotonic"] is True
    assert hud_data["matched_count"] == 1

    gs = _run_cli("grid-status", "--format", "json")
    assert gs.returncode == 0, gs.stderr
    gs_data = json.loads(gs.stdout)
    assert gs_data["grid_id"] == "caption-geometry-grid"
    assert gs_data["axes_count"] > 10
