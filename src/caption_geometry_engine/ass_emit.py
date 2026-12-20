"""Zero-redraw ASS vector progress bar, safe FFmpeg escaper, and SRT/ASS emitter."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .grid_runtime import ResolvedConfig, load_config
from .metrics import pil_to_libass_compensation
from .rebalancer import CaptionCue


class GeometryError(ValueError):
    """Raised when safe caption band geometry or progress bar bounds are invalid."""


@dataclass(frozen=True)
class SafeCaptionBand:
    """Normalized [0, 1] viewport band dedicated to subtitle rendering."""

    left_ratio: float
    top_ratio: float
    right_ratio: float
    bottom_ratio: float

    @classmethod
    def from_config(cls, cfg: ResolvedConfig) -> SafeCaptionBand:
        raw = cfg.const("safe_band")["default"]
        return cls(
            left_ratio=float(raw["left_ratio"]),
            top_ratio=float(raw["top_ratio"]),
            right_ratio=float(raw["right_ratio"]),
            bottom_ratio=float(raw["bottom_ratio"]),
        )


@dataclass(frozen=True)
class ProgressBarSpec:
    """Geometry and color parameters for a zero-redraw vector progress bar."""

    x: int
    y: int
    width: int
    height: int
    start_sec: float
    end_sec: float
    track_bgr: str
    track_alpha: str
    fill_bgr: str
    fill_alpha: str


def escape_ass_text(text: str) -> str:
    """Escape ASS override control characters and normalize line breaks."""
    return (
        text.replace("\\", "\\\\")
        .replace("{", "\\{")
        .replace("}", "\\}")
        .replace("\n", "\\N")
    )


def escape_ffmpeg_filter_value(
    value: str,
    nest_level: int = 1,
    config: ResolvedConfig | None = None,
    quote_escape_mode: str | None = None,
    escape_graph_delimiters: bool = False,
) -> str:
    """Escape option values across arbitrary FFmpeg filtergraph nesting levels."""
    cfg = config or load_config()
    esc = cfg.const("ffmpeg_escape")
    mode = quote_escape_mode or str(cfg.param("quote_escape_mode"))
    levels = max(1, int(nest_level))
    out = value
    for _ in range(levels):
        out = out.replace("\\", str(esc["backslash_escaped"]))
        out = out.replace(":", str(esc["colon_escaped"]))
        if mode == "filtergraph":
            out = out.replace("'", str(esc["single_quote_filtergraph"]))
        else:
            out = out.replace("'", str(esc["single_quote_backslash"]))
        if escape_graph_delimiters:
            out = out.replace(",", str(esc["comma_escaped"]))
            out = out.replace(";", str(esc["semicolon_escaped"]))
            out = out.replace("[", str(esc["open_bracket_escaped"]))
            out = out.replace("]", str(esc["close_bracket_escaped"]))
    return out


def build_ffmpeg_ass_filter(
    ass_path: str | Path,
    fonts_dir: str | Path | None = None,
    config: ResolvedConfig | None = None,
    nest_level: int = 1,
) -> str:
    """Build a safely escaped FFmpeg ass= video filter specification."""
    cfg = config or load_config()
    escaped_ass = escape_ffmpeg_filter_value(
        str(ass_path),
        nest_level=nest_level,
        config=cfg,
        escape_graph_delimiters=True,
    )
    parts = [f"ass='{escaped_ass}'"]
    if fonts_dir is not None:
        escaped_fonts = escape_ffmpeg_filter_value(
            str(fonts_dir),
            nest_level=nest_level,
            config=cfg,
            escape_graph_delimiters=True,
        )
        parts.append(f"fontsdir='{escaped_fonts}'")
    return ":".join(parts)


def validate_safe_band(
    band: SafeCaptionBand,
    config: ResolvedConfig | None = None,
    subject_band: SafeCaptionBand | None = None,
) -> list[str]:
    """Validate that a caption band fits outer safe margins and avoids subject bands."""
    cfg = config or load_config()
    sb_cfg = cfg.const("safe_band")
    min_outer = float(sb_cfg["min_outer_margin_ratio"])
    min_h = float(sb_cfg["min_band_height_ratio"])
    min_w = float(sb_cfg["min_band_width_ratio"])
    eps = float(sb_cfg["epsilon"])

    errors: list[str] = []
    if band.left_ratio < min_outer - eps:
        errors.append(f"Caption band left_ratio {band.left_ratio} below min margin {min_outer}.")
    if band.right_ratio > 1.0 - min_outer + eps:
        errors.append(f"Caption band right_ratio {band.right_ratio} exceeds safe edge.")
    if band.top_ratio < min_outer - eps:
        errors.append(f"Caption band top_ratio {band.top_ratio} below min margin {min_outer}.")
    if band.bottom_ratio > 1.0 - min_outer + eps:
        errors.append(f"Caption band bottom_ratio {band.bottom_ratio} exceeds safe edge.")
    if band.right_ratio - band.left_ratio < min_w - eps:
        errors.append("Caption band width smaller than min_band_width_ratio.")
    if band.bottom_ratio - band.top_ratio < min_h - eps:
        errors.append("Caption band height smaller than min_band_height_ratio.")
    if subject_band is not None and band.top_ratio < subject_band.bottom_ratio - eps:
        errors.append("Caption band overlaps primary subject band.")
    return errors


def format_srt_timestamp(seconds: float, config: ResolvedConfig | None = None) -> str:
    """Format seconds as deterministic SRT HH:MM:SS,mmm timestamp."""
    cfg = config or load_config()
    ms_per_sec = int(cfg.const("ms_per_sec"))
    sec_per_min = int(cfg.const("seconds_per_minute"))
    sec_per_hr = int(cfg.const("seconds_per_hour"))
    total_ms = max(0, int(round(float(seconds) * float(ms_per_sec))))
    hours = total_ms // (sec_per_hr * ms_per_sec)
    rem = total_ms % (sec_per_hr * ms_per_sec)
    minutes = rem // (sec_per_min * ms_per_sec)
    rem = rem % (sec_per_min * ms_per_sec)
    secs = rem // ms_per_sec
    millis = rem % ms_per_sec
    hw = int(cfg.const("srt_hour_digits"))
    mw = int(cfg.const("srt_minute_digits"))
    sw = int(cfg.const("srt_second_digits"))
    msw = int(cfg.const("srt_ms_digits"))
    return f"{hours:0{hw}d}:{minutes:0{mw}d}:{secs:0{sw}d},{millis:0{msw}d}"


def format_ass_timestamp(seconds: float, config: ResolvedConfig | None = None) -> str:
    """Format seconds as deterministic ASS H:MM:SS.cc timestamp."""
    cfg = config or load_config()
    cs_per_sec = int(cfg.const("cs_per_sec"))
    sec_per_min = int(cfg.const("seconds_per_minute"))
    sec_per_hr = int(cfg.const("seconds_per_hour"))
    total_cs = max(0, int(round(float(seconds) * float(cs_per_sec))))
    hours = total_cs // (sec_per_hr * cs_per_sec)
    rem = total_cs % (sec_per_hr * cs_per_sec)
    minutes = rem // (sec_per_min * cs_per_sec)
    rem = rem % (sec_per_min * cs_per_sec)
    secs = rem // cs_per_sec
    cs = rem % cs_per_sec
    mw = int(cfg.const("srt_minute_digits"))
    sw = int(cfg.const("srt_second_digits"))
    csw = int(cfg.const("ass_cs_digits"))
    return f"{hours}:{minutes:0{mw}d}:{secs:0{sw}d}.{cs:0{csw}d}"


def emit_progress_bar_events(
    duration_sec: float,
    play_res_x: int | None = None,
    play_res_y: int | None = None,
    config: ResolvedConfig | None = None,
    bar_spec: ProgressBarSpec | None = None,
) -> tuple[str, str]:
    """Emit a 2-event zero-redraw ASS vector progress bar using \\an7\\pos\\clip\\t(\\clip)\\p1."""
    cfg = config or load_config()
    style_cfg = cfg.const("ass_style")
    ms_per_sec = int(cfg.const("ms_per_sec"))
    res_x = int(play_res_x) if play_res_x is not None else int(cfg.param("play_res_x"))
    res_y = int(play_res_y) if play_res_y is not None else int(cfg.param("play_res_y"))

    if bar_spec is None:
        bar_h = max(
            int(style_cfg["progress_min_height_px"]),
            int(round(float(res_y) * float(style_cfg["progress_height_ratio"]))),
        )
        edge = str(style_cfg["progress_edge"])
        y_pos = 0 if edge == "top" else max(0, res_y - bar_h)
        spec = ProgressBarSpec(
            x=0,
            y=y_pos,
            width=res_x,
            height=bar_h,
            start_sec=0.0,
            end_sec=max(0.0, float(duration_sec)),
            track_bgr=str(style_cfg["progress_track_colour"]),
            track_alpha=str(style_cfg["progress_track_alpha"]),
            fill_bgr=str(style_cfg["progress_fill_colour"]),
            fill_alpha=str(style_cfg["progress_fill_alpha"]),
        )
    else:
        spec = bar_spec

    if spec.width <= 0 or spec.height <= 0:
        raise GeometryError("Progress bar width and height must be positive.")
    if spec.end_sec <= spec.start_sec:
        raise GeometryError("Progress bar end_sec must exceed start_sec.")

    start_ts = format_ass_timestamp(spec.start_sec, cfg)
    end_ts = format_ass_timestamp(spec.end_sec, cfg)
    dur_ms = max(1, int(round((spec.end_sec - spec.start_sec) * float(ms_per_sec))))
    x_end = spec.x + spec.width
    y_end = spec.y + spec.height
    style_name = str(style_cfg["progress_style_name"])
    track_layer = int(style_cfg["progress_track_layer"])
    fill_layer = int(style_cfg["progress_fill_layer"])
    align_tl = int(style_cfg["alignment_top_left"])
    rect_path = f"m 0 0 l {spec.width} 0 l {spec.width} {spec.height} l 0 {spec.height}"

    track_event = (
        f"Dialogue: {track_layer},{start_ts},{end_ts},{style_name},,0,0,0,,"
        f"{{\\an{align_tl}\\pos({spec.x},{spec.y})\\p1"
        f"\\1c&H{spec.track_bgr}&\\1a&H{spec.track_alpha}&\\bord0\\shad0}}"
        f"{rect_path}{{\\p0}}"
    )
    fill_event = (
        f"Dialogue: {fill_layer},{start_ts},{end_ts},{style_name},,0,0,0,,"
        f"{{\\an{align_tl}\\pos({spec.x},{spec.y})"
        f"\\clip({spec.x},{spec.y},{spec.x},{y_end})"
        f"\\t(0,{dur_ms},\\clip({spec.x},{spec.y},{x_end},{y_end}))"
        f"\\p1\\1c&H{spec.fill_bgr}&\\1a&H{spec.fill_alpha}&\\bord0\\shad0}}"
        f"{rect_path}{{\\p0}}"
    )
    return track_event, fill_event


def emit_srt(
    cues: tuple[CaptionCue, ...] | list[CaptionCue],
    config: ResolvedConfig | None = None,
) -> str:
    """Emit deterministic SubRip (.srt) text for ordered cues."""
    cfg = config or load_config()
    blocks: list[str] = []
    for idx, cue in enumerate(cues, start=1):
        start_ts = format_srt_timestamp(cue.start, cfg)
        end_ts = format_srt_timestamp(cue.end, cfg)
        blocks.append(f"{idx}\n{start_ts} --> {end_ts}\n{cue.text}\n")
    return "\n".join(blocks)


def _format_karaoke_text(cue: CaptionCue, cs_per_sec: int) -> str:
    parts: list[str] = []
    for word in cue.words:
        dur_cs = max(1, int(round((word.end - word.start) * float(cs_per_sec))))
        parts.append(f"{{\\k{dur_cs}}}{escape_ass_text(word.text)}")
    return " ".join(parts)


def emit_ass(
    cues: tuple[CaptionCue, ...] | list[CaptionCue],
    config: ResolvedConfig | None = None,
    play_res_x: int | None = None,
    play_res_y: int | None = None,
    band: SafeCaptionBand | None = None,
    subject_band: SafeCaptionBand | None = None,
    include_progress_bar: bool = False,
    duration_sec: float | None = None,
    karaoke: bool = False,
    font_path: str | Path | None = None,
) -> str:
    """Emit ASS script with compensated font metrics, safe band margins, and optional progress bar."""
    cfg = config or load_config()
    style_cfg = cfg.const("ass_style")
    cs_per_sec = int(cfg.const("cs_per_sec"))
    res_x = int(play_res_x) if play_res_x is not None else int(cfg.param("play_res_x"))
    res_y = int(play_res_y) if play_res_y is not None else int(cfg.param("play_res_y"))
    active_band = band or SafeCaptionBand.from_config(cfg)
    band_errors = validate_safe_band(active_band, cfg, subject_band=subject_band)
    if band_errors:
        raise GeometryError("; ".join(band_errors))

    comp = pil_to_libass_compensation(
        target_px=float(cfg.param("base_font_px")),
        config=cfg,
        font_path=font_path,
    )
    ass_font_size = max(1, int(round(comp.libass_font_size)))
    margin_left = int(round(active_band.left_ratio * float(res_x)))
    margin_right = int(round((1.0 - active_band.right_ratio) * float(res_x)))
    margin_vertical = int(round((1.0 - active_band.bottom_ratio) * float(res_y)))

    style_name = str(style_cfg["style_name"])
    prog_style_name = str(style_cfg["progress_style_name"])
    font_name = str(style_cfg["font_name"])
    pri = str(style_cfg["primary_colour"])
    sec = str(style_cfg["secondary_colour"])
    out_col = str(style_cfg["outline_colour"])
    back_col = str(style_cfg["back_colour"])
    bold = int(style_cfg["bold_flag"])
    italic = int(style_cfg["italic_flag"])
    underline = int(style_cfg["underline_flag"])
    strikeout = int(style_cfg["strikeout_flag"])
    scale_pct = int(style_cfg["scale_percent"])
    spacing = int(style_cfg["spacing_px"])
    angle = int(style_cfg["angle_deg"])
    border_style = int(style_cfg["border_style"])
    outline = int(style_cfg["outline_px"])
    shadow = int(style_cfg["shadow_px"])
    align_bc = int(style_cfg["alignment_bottom_center"])
    align_tl = int(style_cfg["alignment_top_left"])
    encoding = int(style_cfg["encoding"])
    wrap_style = int(style_cfg["wrap_style"])
    layer = int(style_cfg["dialogue_layer"])

    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {res_x}",
        f"PlayResY: {res_y}",
        f"WrapStyle: {wrap_style}",
        "ScaledBorderAndShadow: yes",
        f"; FontMetricCompensation: target_px={comp.target_px} em_to_line_ratio={comp.em_to_line_ratio} source={comp.source}",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
        "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
        "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        (
            f"Style: {style_name},{font_name},{ass_font_size},{pri},{sec},{out_col},{back_col},"
            f"{bold},{italic},{underline},{strikeout},{scale_pct},{scale_pct},{spacing},{angle},"
            f"{border_style},{outline},{shadow},{align_bc},{margin_left},{margin_right},{margin_vertical},{encoding}"
        ),
        (
            f"Style: {prog_style_name},{font_name},{ass_font_size},{pri},{sec},{out_col},{back_col},"
            f"0,0,0,0,{scale_pct},{scale_pct},0,0,1,0,0,{align_tl},0,0,0,{encoding}"
        ),
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    for cue in cues:
        start_ts = format_ass_timestamp(cue.start, cfg)
        end_ts = format_ass_timestamp(cue.end, cfg)
        speaker = cue.speaker.replace(",", " ")
        payload = _format_karaoke_text(cue, cs_per_sec) if karaoke else escape_ass_text(cue.text)
        lines.append(f"Dialogue: {layer},{start_ts},{end_ts},{style_name},{speaker},0,0,0,,{payload}")

    if include_progress_bar:
        total_dur = duration_sec
        if total_dur is None:
            total_dur = max((cue.end for cue in cues), default=0.0)
        if total_dur > 0.0:
            track_ev, fill_ev = emit_progress_bar_events(
                duration_sec=total_dur,
                play_res_x=res_x,
                play_res_y=res_y,
                config=cfg,
            )
            lines.append(track_ev)
            lines.append(fill_ev)

    return "\n".join(lines) + "\n"
