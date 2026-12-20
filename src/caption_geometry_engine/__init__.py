"""Pure-stdlib subtitle geometry, alignment, metric compensation, and HUD anchoring."""

from __future__ import annotations

from .aligner import (
    AlignedWord,
    AlignmentResult,
    AsrWord,
    align_script_to_asr,
    fallback_punct_weighted_align,
)
from .ass_emit import (
    GeometryError,
    ProgressBarSpec,
    SafeCaptionBand,
    build_ffmpeg_ass_filter,
    emit_ass,
    emit_progress_bar_events,
    emit_srt,
    escape_ass_text,
    escape_ffmpeg_filter_value,
    validate_safe_band,
)
from .grid_runtime import (
    ConfigError,
    GridLedger,
    NodeGrid,
    ParameterBounds,
    ResolvedConfig,
    get_grid_status,
    load_config,
)
from .hud_anchor import (
    AnchoredHudEvent,
    HudAnchorResult,
    HudLabel,
    anchor_hud_labels,
)
from .metrics import (
    FontCompensation,
    TruncationCase,
    TruncationReport,
    WidthFitResult,
    measure_text_width,
    pil_to_libass_compensation,
    simulate_truncation,
    solve_width_fit,
)
from .rebalancer import (
    CaptionCue,
    RebalanceReport,
    WordToken,
    chunk_and_rebalance_words,
    rebalance_cues,
    validate_cue_invariants,
)

__all__ = [
    "AlignedWord",
    "AlignmentResult",
    "AnchoredHudEvent",
    "AsrWord",
    "CaptionCue",
    "ConfigError",
    "FontCompensation",
    "GeometryError",
    "GridLedger",
    "HudAnchorResult",
    "HudLabel",
    "NodeGrid",
    "ParameterBounds",
    "ProgressBarSpec",
    "RebalanceReport",
    "ResolvedConfig",
    "SafeCaptionBand",
    "TruncationCase",
    "TruncationReport",
    "WidthFitResult",
    "WordToken",
    "align_script_to_asr",
    "anchor_hud_labels",
    "build_ffmpeg_ass_filter",
    "chunk_and_rebalance_words",
    "emit_ass",
    "emit_progress_bar_events",
    "emit_srt",
    "escape_ass_text",
    "escape_ffmpeg_filter_value",
    "fallback_punct_weighted_align",
    "get_grid_status",
    "load_config",
    "measure_text_width",
    "pil_to_libass_compensation",
    "rebalance_cues",
    "simulate_truncation",
    "solve_width_fit",
    "validate_cue_invariants",
    "validate_safe_band",
]
