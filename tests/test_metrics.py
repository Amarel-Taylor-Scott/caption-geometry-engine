"""Tests for font metric compensation, 4-stage width fit solver, and truncation simulator."""

from __future__ import annotations

import pytest

from caption_geometry_engine import (
    load_config,
    measure_text_width,
    pil_to_libass_compensation,
    simulate_truncation,
    solve_width_fit,
)
from caption_geometry_engine import metrics as metrics_mod


def test_pil_to_libass_compensation_exact_ratio() -> None:
    comp = pil_to_libass_compensation(target_px=60.0, ascent=55.0, descent=15.0)
    assert comp.line_height_px == 70.0
    assert comp.em_to_line_ratio == pytest.approx(60.0 / 70.0, abs=0.001)
    assert comp.libass_font_size == pytest.approx(70.0, abs=0.001)
    assert comp.right_edge_pad_px > 0.0
    assert comp.source == "explicit"


def test_pil_to_libass_compensation_with_units_per_em() -> None:
    comp = pil_to_libass_compensation(
        target_px=48.0,
        ascent=1854.0,
        descent=434.0,
        units_per_em=2048.0,
    )
    assert comp.em_to_line_ratio == pytest.approx(2048.0 / 2288.0, abs=0.001)
    assert comp.libass_font_size == pytest.approx(48.0 * 2288.0 / 2048.0, abs=0.01)


def test_pillow_absent_fallback_is_deterministic(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(metrics_mod, "_PILImageFont", None)
    width_mono, src_mono = measure_text_width("ABC", font_px=50.0, gap_px=0.0, profile="monospace")
    assert src_mono == "table:monospace"
    assert width_mono == pytest.approx(3 * 0.6 * 50.0, abs=0.001)
    comp = pil_to_libass_compensation(target_px=50.0, profile="monospace")
    assert comp.source == "table:monospace"
    assert comp.em_to_line_ratio == pytest.approx(50.0 / (50.0 * 1.15), abs=0.001)


def test_four_stage_width_fit_solver_hits_every_stage() -> None:
    cfg = load_config("default")  # base_font=56, min_font=34, base_gap=2.0, min_gap=0.0, min_fit=0.75
    sample = "Deterministic caption geometry"

    w_base, _ = measure_text_width(sample, 56.0, 2.0, cfg)
    w_min_gap, _ = measure_text_width(sample, 56.0, 0.0, cfg)
    w_min_font, _ = measure_text_width(sample, 34.0, 0.0, cfg)

    s1 = solve_width_fit(sample, w_base + 50.0, config=cfg)
    assert s1.stage == "measure"
    assert s1.fits is True and s1.fit_ratio == 1.0

    mid_gap_budget = (w_base + w_min_gap) / 2.0
    s2 = solve_width_fit(sample, mid_gap_budget, config=cfg)
    assert s2.stage == "compress_gap"
    assert s2.fits is True
    assert s2.gap_px < 2.0

    mid_font_budget = (w_min_gap + w_min_font) / 2.0
    s3 = solve_width_fit(sample, mid_font_budget, config=cfg)
    assert s3.stage == "shrink_font"
    assert s3.fits is True
    assert 34.0 <= s3.font_px < 56.0
    assert s3.virtual_scale < 1.0

    tight_budget = w_min_font * 0.85
    s4 = solve_width_fit(sample, tight_budget, config=cfg)
    assert s4.stage == "horizontal_fit"
    assert s4.fits is True
    assert s4.fit_ratio < 1.0
    assert s4.fscx_percent < 100.0
    assert s4.virtual_scale < (34.0 / 56.0)

    impossible = solve_width_fit(sample, w_min_font * 0.4, config=cfg)
    assert impossible.stage == "horizontal_fit"
    assert impossible.overflow is True
    assert impossible.fit_ratio == cfg.param("min_fit_ratio")


def test_truncation_simulator_flags_alnum_non_space_cuts() -> None:
    text = "alpha bravo charlie delta echo foxtrot golf hotel india juliett kilo lima"
    report = simulate_truncation(text)
    assert [c.max_chars for c in report.cases] == [35, 40, 55, 60, 70]
    assert report.mid_word_count > 0
    for case in report.cases:
        if case.truncated:
            prefix = text[: case.max_chars]
            nxt = text[case.max_chars]
            expected_mid = prefix[-1].isalnum() and not nxt.isspace()
            assert case.mid_word is expected_mid

    clean = simulate_truncation("exact break here", budgets=[5, 11])
    assert clean.mid_word_count == 0
    assert clean.cases[0].truncated is True
    assert clean.cases[0].mid_word is False
