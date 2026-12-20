---
name: caption-geometry-engine
description: Run pure-stdlib subtitle geometry, orphan-free karaoke cue rebalancing, exact-script word alignment with punctuation-weighted fallback, PIL-to-libass font metric compensation, 4-stage width fitting, mid-word truncation checks, zero-redraw ASS vector progress bars, safe nested FFmpeg filtergraph escaping, and monotonic fuzzy HUD word anchoring.
---

# Caption Geometry Engine

Use the pure-stdlib `caption-geometry-engine` package (`pip install -e .`; CLI: `caption-geometry-engine` or `python3 -m caption_geometry_engine`) for deterministic subtitle timing, alignment, layout math, and ASS/SRT emission with zero network calls or local models.

## CLI Workflows

1. Orphan-free karaoke cue rebalancing (strictly ordered disjoint intervals):
   ```bash
   caption-geometry-engine rebalance --input words.json --regime vertical_short --format json
   ```

2. Exact-script chunk-to-word timing alignment (preserves written spelling and punctuation across ASR merges/splits; omit `--asr` for the punctuation-weighted fallback ladder):
   ```bash
   caption-geometry-engine align --script "Exact written line, with pauses." --asr asr.json --format json
   caption-geometry-engine align --script "Fallback line, timed cleanly." --start 0.0 --end 3.0 --format text
   ```

3. Safe-band ASS and SRT emission with optional `\k` karaoke tags, 2-event zero-redraw vector progress bar, and escaped FFmpeg `ass=` filter output:
   ```bash
   caption-geometry-engine emit-ass --input words.json --output out.ass --srt-output out.srt --progress-bar --karaoke --ffmpeg-filter
   ```

4. Mid-word truncation audit across `35/40/55/60/70` character budgets (flags `alnum` to non-space cuts):
   ```bash
   caption-geometry-engine check-truncation --text "Headline to test across viewport budgets" --format text --fail-on-findings
   ```

5. Monotonic sliding-window fuzzy HUD label anchoring:
   ```bash
   caption-geometry-engine anchor-hud --labels labels.json --words words.json --format json
   ```

6. Inspect the configuration settings grid and lifecycle ledger:
   ```bash
   caption-geometry-engine grid-status --format json
   ```

## Core Python API

- `rebalancer.py`: `WordToken`, `CaptionCue`, `rebalance_cues`, `chunk_and_rebalance_words`, `validate_cue_invariants`
- `aligner.py`: `AsrWord`, `AlignedWord`, `align_script_to_asr`, `fallback_punct_weighted_align`
- `metrics.py`: `pil_to_libass_compensation`, `measure_text_width`, `solve_width_fit`, `simulate_truncation`
- `ass_emit.py`: `SafeCaptionBand`, `validate_safe_band`, `escape_ffmpeg_filter_value`, `build_ffmpeg_ass_filter`, `emit_progress_bar_events`, `emit_srt`, `emit_ass`
- `hud_anchor.py`: `HudLabel`, `anchor_hud_labels`

## Configuration Grid

All tunable thresholds, font metric fallback tables (used whenever Pillow is absent or no TTF/OTF path is given), punctuation weights, truncation budgets, ASS/SRT colors, safe band margins, and gate tokens live in `config/caption_grid.json`.

Regimes: `default`, `vertical_short`, `landscape_broadcast`, and `strict_accessibility`.

## Verification

```bash
PYTHONPATH=src python3 -m pytest -q
```
