"""Command-line interface for caption-geometry-engine."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from .aligner import AsrWord, align_script_to_asr, fallback_punct_weighted_align
from .ass_emit import (
    GeometryError,
    build_ffmpeg_ass_filter,
    emit_ass,
    emit_srt,
)
from .grid_runtime import ConfigError, ResolvedConfig, get_grid_status, load_config
from .hud_anchor import HudLabel, anchor_hud_labels
from .metrics import simulate_truncation
from .rebalancer import CaptionCue, WordToken, chunk_and_rebalance_words, rebalance_cues


def _read_json_file(path_str: str) -> Any:
    path = Path(path_str)
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_text_or_stdout(content: str, output_path: str | None) -> None:
    if output_path:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    else:
        sys.stdout.write(content)
        if not content.endswith("\n"):
            sys.stdout.write("\n")


def _dump_json(payload: dict[str, Any], cfg: ResolvedConfig) -> str:
    return json.dumps(payload, indent=int(cfg.const("json_indent")), ensure_ascii=False) + "\n"


def _parse_words(raw_items: list[dict[str, Any]]) -> list[WordToken]:
    words: list[WordToken] = []
    for item in raw_items:
        label = item.get("text") if "text" in item else item.get("word", "")
        words.append(
            WordToken(
                text=str(label),
                start=float(item["start"]),
                end=float(item["end"]),
                speaker=str(item.get("speaker", "")),
            )
        )
    return words


def _parse_cues_or_words(payload: Any, cfg: ResolvedConfig) -> tuple[CaptionCue, ...]:
    items = payload["cues"] if isinstance(payload, dict) and "cues" in payload else (
        payload["words"] if isinstance(payload, dict) and "words" in payload else payload
    )
    if not isinstance(items, list):
        raise ValueError("Expected JSON list of cues or words.")
    if not items:
        return ()
    if isinstance(items[0], dict) and "words" in items[0]:
        cues: list[CaptionCue] = []
        for idx, raw in enumerate(items, start=1):
            cue_words = tuple(_parse_words(list(raw["words"])))
            start = float(raw.get("start", cue_words[0].start if cue_words else 0.0))
            end = float(raw.get("end", cue_words[-1].end if cue_words else 0.0))
            cues.append(
                CaptionCue(
                    cue_id=int(raw.get("cue_id", idx)),
                    words=cue_words,
                    start=start,
                    end=end,
                    speaker=str(raw.get("speaker", "")),
                )
            )
        return tuple(cues)
    words = _parse_words(items)
    report = chunk_and_rebalance_words(words, cfg)
    return report.cues


def _cmd_rebalance(args: argparse.Namespace, cfg: ResolvedConfig) -> int:
    payload = _read_json_file(args.input)
    items = payload["cues"] if isinstance(payload, dict) and "cues" in payload else (
        payload["words"] if isinstance(payload, dict) and "words" in payload else payload
    )
    if not isinstance(items, list):
        raise ValueError("Input JSON must contain a list of cues or words.")
    if items and isinstance(items[0], dict) and "words" in items[0]:
        cues = _parse_cues_or_words(payload, cfg)
        report = rebalance_cues(cues, cfg)
    else:
        words = _parse_words(items)
        report = chunk_and_rebalance_words(words, cfg)

    if args.format == "json":
        _write_text_or_stdout(_dump_json(report.to_dict(), cfg), args.output)
    else:
        lines = [
            f"cues={len(report.cues)} orphans_before={report.orphans_before} "
            f"orphans_after={report.orphans_after} invariants_ok={report.invariants_ok}"
        ]
        for cue in report.cues:
            lines.append(f"[{cue.cue_id}] {cue.start} -> {cue.end}: {cue.text}")
        for violation in report.violations:
            lines.append(f"VIOLATION: {violation}")
        _write_text_or_stdout("\n".join(lines) + "\n", args.output)
    return int(cfg.const("exit_code_ok")) if report.invariants_ok else int(cfg.const("exit_code_findings"))


def _cmd_align(args: argparse.Namespace, cfg: ResolvedConfig) -> int:
    if args.script_file:
        script_text = Path(args.script_file).read_text(encoding="utf-8")
    elif args.script is not None:
        script_text = str(args.script)
    else:
        raise ValueError("Provide --script or --script-file.")

    if args.asr:
        raw_asr = _read_json_file(args.asr)
        raw_list = raw_asr["words"] if isinstance(raw_asr, dict) and "words" in raw_asr else raw_asr
        asr_words = [
            AsrWord(
                word=str(item.get("word", item.get("text", ""))),
                start=float(item["start"]),
                end=float(item["end"]),
                confidence=float(item.get("confidence", 1.0)),
            )
            for item in raw_list
        ]
        result = align_script_to_asr(
            script_text=script_text,
            asr_words=asr_words,
            config=cfg,
            span_start=float(args.start),
            span_end=float(args.end) if args.end is not None else None,
        )
    else:
        result = fallback_punct_weighted_align(
            script_text=script_text,
            start_sec=float(args.start),
            end_sec=float(args.end) if args.end is not None else None,
            config=cfg,
        )

    if args.format == "json":
        _write_text_or_stdout(_dump_json(result.to_dict(), cfg), args.output)
    else:
        lines = [
            f"method={result.method} words={len(result.words)} "
            f"coverage={result.asr_coverage_ratio} fallback_spans={result.fallback_spans}"
        ]
        for word in result.words:
            lines.append(f"{word.start} -> {word.end} [{word.source}] {word.text}")
        _write_text_or_stdout("\n".join(lines) + "\n", args.output)
    return int(cfg.const("exit_code_ok"))


def _cmd_emit_ass(args: argparse.Namespace, cfg: ResolvedConfig) -> int:
    payload = _read_json_file(args.input)
    cues = _parse_cues_or_words(payload, cfg)
    ass_text = emit_ass(
        cues=cues,
        config=cfg,
        play_res_x=args.res_x,
        play_res_y=args.res_y,
        include_progress_bar=bool(args.progress_bar),
        duration_sec=args.duration,
        karaoke=bool(args.karaoke),
        font_path=args.font_path,
    )
    if args.srt_output:
        srt_text = emit_srt(cues, cfg)
        _write_text_or_stdout(srt_text, args.srt_output)
    if args.output:
        _write_text_or_stdout(ass_text, args.output)
        if args.ffmpeg_filter:
            filt = build_ffmpeg_ass_filter(args.output, config=cfg)
            sys.stdout.write(filt + "\n")
    else:
        sys.stdout.write(ass_text)
    return int(cfg.const("exit_code_ok"))


def _cmd_check_truncation(args: argparse.Namespace, cfg: ResolvedConfig) -> int:
    if args.input_file:
        text = Path(args.input_file).read_text(encoding="utf-8").strip()
    elif args.text is not None:
        text = str(args.text)
    else:
        raise ValueError("Provide --text or --input-file.")

    budgets: list[int] | None = None
    if args.budgets:
        budgets = [int(part.strip()) for part in str(args.budgets).split(",") if part.strip()]

    report = simulate_truncation(text=text, budgets=budgets, config=cfg)
    if args.format == "json":
        _write_text_or_stdout(_dump_json(report.to_dict(), cfg), args.output)
    else:
        lines = [
            f"chars={report.char_length} mid_word_cuts={report.mid_word_count} "
            f"forbidden_dash={report.has_forbidden_dash}"
        ]
        for case in report.cases:
            flag = " MID-WORD" if case.mid_word else ""
            lines.append(f"{case.label} ({case.max_chars}): {case.visible}{flag}")
        _write_text_or_stdout("\n".join(lines) + "\n", args.output)

    has_findings = report.mid_word_count > 0 or report.has_forbidden_dash
    if args.fail_on_findings and has_findings:
        return int(cfg.const("exit_code_findings"))
    return int(cfg.const("exit_code_ok"))


def _cmd_anchor_hud(args: argparse.Namespace, cfg: ResolvedConfig) -> int:
    raw_labels = _read_json_file(args.labels)
    label_list = raw_labels["labels"] if isinstance(raw_labels, dict) and "labels" in raw_labels else raw_labels
    labels = [
        HudLabel(
            label_id=str(item.get("label_id", item.get("id", f"hud_{idx}"))),
            cue_text=str(item.get("cue_text", item.get("text", ""))),
            default_start=float(item.get("default_start", item.get("start", 0.0))),
            end=float(item["end"]) if item.get("end") is not None else None,
        )
        for idx, item in enumerate(label_list, start=1)
    ]

    raw_words = _read_json_file(args.words)
    word_list = raw_words["words"] if isinstance(raw_words, dict) and "words" in raw_words else raw_words
    words = _parse_words(word_list)
    result = anchor_hud_labels(
        labels=labels,
        words=words,
        config=cfg,
        total_duration_sec=args.duration,
    )
    if args.format == "json":
        _write_text_or_stdout(_dump_json(result.to_dict(), cfg), args.output)
    else:
        lines = [
            f"events={len(result.events)} matched={result.matched_count} "
            f"fallback={result.fallback_count} monotonic={result.monotonic}"
        ]
        for event in result.events:
            lines.append(
                f"[{event.label_id}] {event.start} -> {event.end} ({event.method}, "
                f"score={event.score}) {event.cue_text}"
            )
        _write_text_or_stdout("\n".join(lines) + "\n", args.output)
    return int(cfg.const("exit_code_ok")) if result.monotonic else int(cfg.const("exit_code_findings"))


def _cmd_grid_status(args: argparse.Namespace, cfg: ResolvedConfig) -> int:
    status = get_grid_status(regime=args.regime, config_dir=args.config_dir)
    if args.format == "json":
        _write_text_or_stdout(_dump_json(status, cfg), None)
    else:
        lines = [
            f"tool={status['tool']} version={status['version']}",
            f"grid_id={status['grid_id']} generation={status['generation']}",
            f"active_regime={status['active_regime']} axes={status['axes_count']} constraints={status['constraints_count']}",
        ]
        for name, info in status["regimes"].items():
            lines.append(
                f"regime={name} stage={info['stage']} saturated={info['saturated_axes']}"
            )
        _write_text_or_stdout("\n".join(lines) + "\n", None)
    return int(cfg.const("exit_code_ok"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="caption-geometry-engine",
        description="Pure-stdlib subtitle geometry, alignment, metric compensation, and HUD anchoring.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--regime", default=None, help="Configuration grid regime name.")
    common.add_argument("--config-dir", default=None, help="Optional override directory for caption_grid.json.")
    common.add_argument("--format", choices=["json", "text"], default="json", help="Output format.")
    common.add_argument("--output", default=None, help="Optional output file path.")

    p_reb = sub.add_parser("rebalance", parents=[common], help="Orphan-free karaoke cue rebalancer.")
    p_reb.add_argument("--input", required=True, help="JSON file of cues or word tokens.")

    p_aln = sub.add_parser("align", parents=[common], help="Exact-script word alignment with fallback ladder.")
    p_aln.add_argument("--script", default=None, help="Exact written script string.")
    p_aln.add_argument("--script-file", default=None, help="Path to exact written script text file.")
    p_aln.add_argument("--asr", default=None, help="Optional ASR word timestamps JSON.")
    p_aln.add_argument("--start", type=float, default=0.0, help="Fallback span start seconds.")
    p_aln.add_argument("--end", type=float, default=None, help="Fallback span end seconds.")

    p_ass = sub.add_parser("emit-ass", parents=[common], help="Emit ASS (and optional SRT) inside safe band.")
    p_ass.add_argument("--input", required=True, help="JSON file of cues or word tokens.")
    p_ass.add_argument("--srt-output", default=None, help="Optional sidecar SRT output path.")
    p_ass.add_argument("--res-x", type=int, default=None, help="PlayResX override.")
    p_ass.add_argument("--res-y", type=int, default=None, help="PlayResY override.")
    p_ass.add_argument("--duration", type=float, default=None, help="Progress bar duration override.")
    p_ass.add_argument("--font-path", default=None, help="Optional TTF/OTF path for Pillow metrics.")
    p_ass.add_argument("--progress-bar", action="store_true", help="Include 2-event zero-redraw ASS progress bar.")
    p_ass.add_argument("--karaoke", action="store_true", help="Emit word-level \\k karaoke timing tags.")
    p_ass.add_argument("--ffmpeg-filter", action="store_true", help="Print escaped FFmpeg ass= filter string.")

    p_trn = sub.add_parser("check-truncation", parents=[common], help="Simulate mid-word truncation across budgets.")
    p_trn.add_argument("--text", default=None, help="Input headline or caption string.")
    p_trn.add_argument("--input-file", default=None, help="Path to text file to check.")
    p_trn.add_argument("--budgets", default=None, help="Optional comma-separated char budget list.")
    p_trn.add_argument("--fail-on-findings", action="store_true", help="Exit nonzero on mid-word cuts or forbidden dash.")

    p_hud = sub.add_parser("anchor-hud", parents=[common], help="Monotonic sliding-window fuzzy HUD word anchoring.")
    p_hud.add_argument("--labels", required=True, help="JSON file of ordered HUD labels.")
    p_hud.add_argument("--words", required=True, help="JSON file of timed word tokens.")
    p_hud.add_argument("--duration", type=float, default=None, help="Optional timeline end duration seconds.")

    sub.add_parser("grid-status", parents=[common], help="Inspect configuration settings grid and ledger.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        cfg = load_config(regime=args.regime, config_dir=args.config_dir)
        handlers = {
            "rebalance": _cmd_rebalance,
            "align": _cmd_align,
            "emit-ass": _cmd_emit_ass,
            "check-truncation": _cmd_check_truncation,
            "anchor-hud": _cmd_anchor_hud,
            "grid-status": _cmd_grid_status,
        }
        return handlers[args.command](args, cfg)
    except (ConfigError, GeometryError, ValueError, OSError, KeyError, json.JSONDecodeError) as exc:
        cfg_fallback = None
        try:
            cfg_fallback = load_config()
            err_code = int(cfg_fallback.const("exit_code_error"))
        except ConfigError:
            err_code = 1
        sys.stderr.write(f"error: {exc}\n")
        return err_code


if __name__ == "__main__":
    raise SystemExit(main())
