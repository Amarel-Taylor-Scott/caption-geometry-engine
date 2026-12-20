"""PIL-to-libass metric compensation, 4-stage width fit solver, and truncation simulator."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .grid_runtime import ResolvedConfig, load_config

try:
    from PIL import ImageFont as _PILImageFont  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - exercised when Pillow is absent
    _PILImageFont = None


@dataclass(frozen=True)
class FontCompensation:
    """PIL em-square to libass ascent+descent compensation parameters."""

    target_px: float
    ascent: float
    descent: float
    line_height_px: float
    em_to_line_ratio: float
    libass_font_size: float
    naive_libass_em_px: float
    right_edge_pad_px: float
    source: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_px": self.target_px,
            "ascent": self.ascent,
            "descent": self.descent,
            "line_height_px": self.line_height_px,
            "em_to_line_ratio": self.em_to_line_ratio,
            "libass_font_size": self.libass_font_size,
            "naive_libass_em_px": self.naive_libass_em_px,
            "right_edge_pad_px": self.right_edge_pad_px,
            "source": self.source,
        }


@dataclass(frozen=True)
class WidthFitResult:
    """Result from the 4-stage width fit solver."""

    stage: str
    fits: bool
    overflow: bool
    base_font_px: float
    font_px: float
    base_gap_px: float
    gap_px: float
    measured_width_px: float
    effective_width_px: float
    max_width_px: float
    fit_ratio: float
    fscx_percent: float
    virtual_scale: float
    metric_source: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "fits": self.fits,
            "overflow": self.overflow,
            "base_font_px": self.base_font_px,
            "font_px": self.font_px,
            "base_gap_px": self.base_gap_px,
            "gap_px": self.gap_px,
            "measured_width_px": self.measured_width_px,
            "effective_width_px": self.effective_width_px,
            "max_width_px": self.max_width_px,
            "fit_ratio": self.fit_ratio,
            "fscx_percent": self.fscx_percent,
            "virtual_scale": self.virtual_scale,
            "metric_source": self.metric_source,
        }


@dataclass(frozen=True)
class TruncationCase:
    """Single character-budget truncation probe."""

    label: str
    max_chars: int
    visible: str
    truncated: bool
    mid_word: bool
    cut_boundary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "max_chars": self.max_chars,
            "visible": self.visible,
            "truncated": self.truncated,
            "mid_word": self.mid_word,
            "cut_boundary": self.cut_boundary,
        }


@dataclass(frozen=True)
class TruncationReport:
    """Multi-budget truncation simulation report."""

    source_text: str
    char_length: int
    cases: tuple[TruncationCase, ...]
    mid_word_count: int
    has_forbidden_dash: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_text": self.source_text,
            "char_length": self.char_length,
            "mid_word_count": self.mid_word_count,
            "has_forbidden_dash": self.has_forbidden_dash,
            "cases": [case.to_dict() for case in self.cases],
        }


def _profile_data(cfg: ResolvedConfig, profile: str | None) -> tuple[str, dict[str, Any]]:
    fm_cfg = cfg.const("font_metrics")
    name = profile or str(fm_cfg["default_profile"])
    profiles = fm_cfg["profiles"]
    if name not in profiles:
        valid = ", ".join(sorted(profiles.keys()))
        raise ValueError(f"Unknown font metric profile '{name}'. Valid profiles: {valid}")
    return name, profiles[name]


def _load_pil_font(font_path: str | Path | None, font_px: float) -> Any | None:
    if _PILImageFont is None or not font_path:
        return None
    candidate = Path(font_path)
    if not candidate.is_file():
        return None
    return _PILImageFont.truetype(str(candidate), size=max(1, int(round(font_px))))


def _char_advance_ratio(ch: str, profile: dict[str, Any], fm_cfg: dict[str, Any]) -> float:
    if ch.isspace():
        return float(profile["space_ratio"])
    if ord(ch) >= int(fm_cfg["cjk_codepoint_start"]):
        return float(profile["cjk_ratio"])
    if ch in str(fm_cfg["narrow_chars"]):
        return float(profile["narrow_ratio"])
    if ch in str(fm_cfg["wide_chars"]):
        return float(profile["wide_ratio"])
    if ch.isupper():
        return float(profile["upper_ratio"])
    if ch.isdigit():
        return float(profile["digit_ratio"])
    if not ch.isalnum():
        return float(profile["punct_ratio"])
    return float(profile["normal_ratio"])


def measure_text_width(
    text: str,
    font_px: float,
    gap_px: float = 0.0,
    config: ResolvedConfig | None = None,
    font_path: str | Path | None = None,
    profile: str | None = None,
) -> tuple[float, str]:
    """Measure rendered text width using optional Pillow or deterministic config tables."""
    cfg = config or load_config()
    fm_cfg = cfg.const("font_metrics")
    precision = int(cfg.const("ratio_precision"))
    if not text:
        return 0.0, "empty"

    pil_font = _load_pil_font(font_path, font_px)
    if pil_font is not None:
        bbox = pil_font.getbbox(text)
        if bbox:
            left_px, _top_px, right_px, _bottom_px = bbox
            base_width = float(right_px - left_px)
        else:
            base_width = 0.0
        extra_gap = float(max(0, len(text) - 1)) * max(0.0, float(gap_px))
        return round(base_width + extra_gap, precision), "pillow"

    profile_name, prof = _profile_data(cfg, profile)
    glyph_sum = sum(_char_advance_ratio(ch, prof, fm_cfg) for ch in text)
    base_width = glyph_sum * float(font_px)
    extra_gap = float(max(0, len(text) - 1)) * max(0.0, float(gap_px))
    return round(base_width + extra_gap, precision), f"table:{profile_name}"


def pil_to_libass_compensation(
    target_px: float,
    ascent: float | None = None,
    descent: float | None = None,
    config: ResolvedConfig | None = None,
    units_per_em: float | None = None,
    font_path: str | Path | None = None,
    profile: str | None = None,
) -> FontCompensation:
    """Compute px / (asc + desc) metric compensation eliminating right-edge pill clipping."""
    cfg = config or load_config()
    fm_cfg = cfg.const("font_metrics")
    precision = int(cfg.const("ratio_precision"))
    px = max(1.0, float(target_px))
    source = "explicit"

    if ascent is None or descent is None:
        pil_font = _load_pil_font(font_path, px)
        if pil_font is not None:
            raw_asc, raw_desc = pil_font.getmetrics()
            asc_val = float(raw_asc)
            desc_val = float(raw_desc)
            source = "pillow"
        else:
            profile_name, prof = _profile_data(cfg, profile)
            asc_val = px * float(prof["ascent_ratio"])
            desc_val = px * float(prof["descent_ratio"])
            source = f"table:{profile_name}"
    else:
        asc_val = abs(float(ascent))
        desc_val = abs(float(descent))

    line_height = max(1.0, asc_val + desc_val)
    if units_per_em is not None and float(units_per_em) > 0.0:
        ref_em = float(units_per_em)
        em_to_line = ref_em / line_height
    else:
        em_to_line = px / line_height

    libass_font_size = px / em_to_line
    naive_em = px * em_to_line

    _, prof = _profile_data(cfg, profile)
    overhang_ratio = float(prof["overhang_ratio"])
    min_pad = float(fm_cfg["min_pill_pad_px"])
    comp_factor = float(fm_cfg["pill_compensation_factor"])
    right_pad = max(min_pad, overhang_ratio * px) + (
        abs(libass_font_size - px) * comp_factor
    )
    return FontCompensation(
        target_px=round(px, precision),
        ascent=round(asc_val, precision),
        descent=round(desc_val, precision),
        line_height_px=round(line_height, precision),
        em_to_line_ratio=round(em_to_line, precision),
        libass_font_size=round(libass_font_size, precision),
        naive_libass_em_px=round(naive_em, precision),
        right_edge_pad_px=round(right_pad, precision),
        source=source,
    )


def solve_width_fit(
    text: str,
    max_width_px: float,
    base_font_px: float | None = None,
    config: ResolvedConfig | None = None,
    base_gap_px: float | None = None,
    font_path: str | Path | None = None,
    profile: str | None = None,
) -> WidthFitResult:
    """Solve single-line fit across 4 stages: measure, compress gap, shrink font, horizontal fit."""
    cfg = config or load_config()
    fm_cfg = cfg.const("font_metrics")
    precision = int(cfg.const("ratio_precision"))
    percent_scale = float(cfg.const("percent_scale"))
    eps = float(fm_cfg["fit_epsilon_px"])
    max_iters = int(fm_cfg["fit_solver_max_iterations"])
    font_step = float(fm_cfg["font_step_px"])
    gap_step = float(fm_cfg["gap_step_px"])

    target_max = max(1.0, float(max_width_px))
    start_font = float(base_font_px) if base_font_px is not None else float(cfg.param("base_font_px"))
    min_font = min(start_font, float(cfg.param("min_font_px")))
    start_gap = float(base_gap_px) if base_gap_px is not None else float(cfg.param("base_gap_px"))
    min_gap = min(start_gap, float(cfg.param("min_gap_px")))
    min_fit_ratio = float(cfg.param("min_fit_ratio"))

    # Stage 1: Measure at base font size and base inter-glyph gap.
    width_s1, source = measure_text_width(
        text, start_font, start_gap, cfg, font_path=font_path, profile=profile
    )
    if width_s1 <= target_max + eps:
        return WidthFitResult(
            stage="measure",
            fits=True,
            overflow=False,
            base_font_px=round(start_font, precision),
            font_px=round(start_font, precision),
            base_gap_px=round(start_gap, precision),
            gap_px=round(start_gap, precision),
            measured_width_px=width_s1,
            effective_width_px=width_s1,
            max_width_px=round(target_max, precision),
            fit_ratio=1.0,
            fscx_percent=round(percent_scale, precision),
            virtual_scale=1.0,
            metric_source=source,
        )

    # Stage 2: Compress inter-glyph gap down to min_gap_px while keeping base_font_px.
    width_min_gap, source = measure_text_width(
        text, start_font, min_gap, cfg, font_path=font_path, profile=profile
    )
    if width_min_gap <= target_max + eps:
        gap_count = float(max(1, len(text) - 1))
        overflow_px = max(0.0, width_s1 - target_max)
        solved_gap = max(min_gap, start_gap - (overflow_px / gap_count))
        solved_gap = round(solved_gap, precision)
        for _ in range(max_iters):
            probe, _ = measure_text_width(
                text, start_font, solved_gap, cfg, font_path=font_path, profile=profile
            )
            if probe <= target_max + eps or solved_gap <= min_gap:
                width_min_gap = probe
                break
            solved_gap = max(min_gap, solved_gap - gap_step)
        return WidthFitResult(
            stage="compress_gap",
            fits=True,
            overflow=False,
            base_font_px=round(start_font, precision),
            font_px=round(start_font, precision),
            base_gap_px=round(start_gap, precision),
            gap_px=round(solved_gap, precision),
            measured_width_px=width_min_gap,
            effective_width_px=width_min_gap,
            max_width_px=round(target_max, precision),
            fit_ratio=1.0,
            fscx_percent=round(percent_scale, precision),
            virtual_scale=1.0,
            metric_source=source,
        )

    # Stage 3: Shrink font size at min_gap_px down to min_font_px.
    width_min_font, source = measure_text_width(
        text, min_font, min_gap, cfg, font_path=font_path, profile=profile
    )
    if width_min_font <= target_max + eps:
        scale_guess = target_max / max(eps, width_min_gap)
        solved_font = max(min_font, min(start_font, start_font * scale_guess))
        for _ in range(max_iters):
            probe, _ = measure_text_width(
                text, solved_font, min_gap, cfg, font_path=font_path, profile=profile
            )
            if probe <= target_max + eps or solved_font <= min_font:
                width_min_font = probe
                break
            solved_font = max(min_font, solved_font - font_step)
        return WidthFitResult(
            stage="shrink_font",
            fits=True,
            overflow=False,
            base_font_px=round(start_font, precision),
            font_px=round(solved_font, precision),
            base_gap_px=round(start_gap, precision),
            gap_px=round(min_gap, precision),
            measured_width_px=width_min_font,
            effective_width_px=width_min_font,
            max_width_px=round(target_max, precision),
            fit_ratio=1.0,
            fscx_percent=round(percent_scale, precision),
            virtual_scale=round(solved_font / start_font, precision),
            metric_source=source,
        )

    # Stage 4: Horizontal compression ratio (fit) + virtualScale at min_font_px.
    raw_fit = target_max / max(eps, width_min_font)
    fit_ratio = max(min_fit_ratio, min(1.0, raw_fit))
    effective_width = round(width_min_font * fit_ratio, precision)
    fits_now = effective_width <= target_max + eps
    virtual_scale = fit_ratio * (min_font / start_font)
    return WidthFitResult(
        stage="horizontal_fit",
        fits=fits_now,
        overflow=not fits_now,
        base_font_px=round(start_font, precision),
        font_px=round(min_font, precision),
        base_gap_px=round(start_gap, precision),
        gap_px=round(min_gap, precision),
        measured_width_px=width_min_font,
        effective_width_px=effective_width,
        max_width_px=round(target_max, precision),
        fit_ratio=round(fit_ratio, precision),
        fscx_percent=round(fit_ratio * percent_scale, precision),
        virtual_scale=round(virtual_scale, precision),
        metric_source=source,
    )


def simulate_truncation(
    text: str,
    budgets: list[int] | list[dict[str, Any]] | None = None,
    config: ResolvedConfig | None = None,
) -> TruncationReport:
    """Simulate character-budget truncation and flag alnum to non-space mid-word cuts."""
    cfg = config or load_config()
    trunc_cfg = cfg.const("truncation")
    ellipsis = str(trunc_cfg["ellipsis"])
    hex_radix = int(cfg.const("hex_radix"))
    forbidden_chars = [
        chr(int(spec.removeprefix("U+"), hex_radix))
        for spec in cfg.gates["forbidden_dash_codepoints"]
    ]
    has_forbidden = any(ch in text for ch in forbidden_chars)

    resolved_budgets: list[tuple[str, int]] = []
    if budgets is None:
        for entry in trunc_cfg["budgets"]:
            resolved_budgets.append((str(entry["label"]), int(entry["max_chars"])))
    else:
        for entry in budgets:
            if isinstance(entry, dict):
                resolved_budgets.append((str(entry["label"]), int(entry["max_chars"])))
            else:
                val = int(entry)
                resolved_budgets.append((f"budget_{val}", val))

    cases: list[TruncationCase] = []
    mid_count = 0
    for label, max_chars in resolved_budgets:
        if len(text) <= max_chars:
            cases.append(
                TruncationCase(
                    label=label,
                    max_chars=max_chars,
                    visible=text,
                    truncated=False,
                    mid_word=False,
                    cut_boundary="",
                )
            )
            continue
        prefix = text[:max_chars]
        nxt_char = text[max_chars]
        mid_word = bool(prefix) and prefix[-1].isalnum() and not nxt_char.isspace()
        if mid_word:
            mid_count += 1
        boundary = f"{prefix[-1]}|{nxt_char}" if prefix else f"|{nxt_char}"
        visible = prefix.rstrip() + ellipsis
        cases.append(
            TruncationCase(
                label=label,
                max_chars=max_chars,
                visible=visible,
                truncated=True,
                mid_word=mid_word,
                cut_boundary=boundary,
            )
        )

    return TruncationReport(
        source_text=text,
        char_length=len(text),
        cases=tuple(cases),
        mid_word_count=mid_count,
        has_forbidden_dash=has_forbidden,
    )
