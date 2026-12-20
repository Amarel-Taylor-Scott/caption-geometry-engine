# caption-geometry-engine

Pure Python 3.10+ stdlib package for deterministic subtitle geometry, orphan-free karaoke cue rebalancing, exact-script proportional word alignment, PIL-to-libass font metric compensation, 4-stage width fitting, mid-word truncation simulation, zero-redraw ASS vector progress bars, safe nested FFmpeg filtergraph escaping, and monotonic fuzzy HUD word anchoring.

Zero mandatory runtime dependencies, zero network calls, and zero local model dependencies. An optional Pillow integration measures TTF/OTF files directly when installed and a font path is supplied, falling back deterministically to the glyph metric tables in `config/caption_grid.json`.

## Modules

| Module | Capability | Key Invariant |
| --- | --- | --- |
| `rebalancer.py` | Orphan-free karaoke cue rebalancer (merge, steal, split, expand, shrink) | Strictly ordered disjoint intervals with no 1-word orphan flashes across same-speaker neighbors |
| `aligner.py` | Exact-script proportional chunk-to-word timing mapper and fallback ladder | Preserves written spelling and punctuation even across ASR merges/splits; gap hold plus breathing room |
| `metrics.py` | PIL-to-libass `px / (asc + desc)` compensation, 4-stage width fit solver, truncation simulator | Prevents right-edge pill clipping; flags `alnum` to non-space cuts across `35/40/55/60/70` budgets |
| `ass_emit.py` | Zero-redraw ASS vector progress bar, safe nested FFmpeg escaper, SRT/ASS safe-band emitter | Only 2 ASS Dialogue events (`\an7\pos\clip\t(\clip)\p1`) for progress bars; cues clamped inside safe band |
| `hud_anchor.py` | Monotonic sliding-window fuzzy HUD word anchoring | Chapter and overlay transitions stay strictly non-decreasing in timeline order |
| `grid_runtime.py` | Multi-dimensional `NodeGrid` with `ParameterBounds`, `GridLedger`, and boundary expansion | All tunable thresholds, styles, metric tables, and constants live outside source code |
| `gates.py` | Mechanical conformance scanners | Enforces zero non-identity numeric literals in `src/`, domain-agnostic naming, and zero forbidden dashes |

## Installation

From the repository root:

```bash
python3 -m pip install --no-build-isolation --no-deps -e .
```

Optional Pillow support:

```bash
python3 -m pip install -e ".[pillow]"
```

## CLI Usage

```bash
# Rebalance cues or raw word tokens without 1-word orphan flashes
caption-geometry-engine rebalance --input words.json --regime vertical_short --format json

# Align exact written script to ASR word timings (or omit --asr for fallback ladder)
caption-geometry-engine align --script "Wait, co-op teams re-enter!" --asr asr.json --format json
caption-geometry-engine align --script "Wait, co-op teams re-enter!" --start 0.0 --end 3.0 --format text

# Emit ASS (plus optional SRT sidecar, karaoke \k tags, and 2-event progress bar)
caption-geometry-engine emit-ass --input words.json --output out.ass --srt-output out.srt --progress-bar --karaoke --ffmpeg-filter

# Simulate mid-word truncation across 35/40/55/60/70 char budgets
caption-geometry-engine check-truncation --text "Deterministic caption layout prevents midword clipping" --format text --fail-on-findings

# Anchor ordered HUD labels monotonically onto spoken word timestamps
caption-geometry-engine anchor-hud --labels labels.json --words words.json --format json

# Inspect the configuration settings grid and lifecycle ledger
caption-geometry-engine grid-status --format json
```

Module invocation works identically via `python3 -m caption_geometry_engine`.

## Configuration Settings Grid

All thresholds, font metric profiles, punctuation weights, truncation budgets, ASS/SRT colors, safe caption band ratios, HUD matching weights, and conformance gate lists live in `config/caption_grid.json`.

Declared regimes: `default` (promoted), `vertical_short` (verified), `landscape_broadcast` (verified), and `strict_accessibility` (evaluated).

## Verification

```bash
PYTHONPATH=src python3 -m pytest -q
```

The test suite validates every module, all CLI subcommands, optional Pillow fallback parity, grid clamping and boundary expansion, an AST numeric-literal gate (`{0, 1, -1, 0.0, 1.0}` only across `src/`), a domain-agnostic naming gate, and a zero-em-dash gate across repository files and the companion skill.

## License

Licensed under the MIT License. See [LICENSE](LICENSE).
