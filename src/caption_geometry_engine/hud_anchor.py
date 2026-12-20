"""Monotonic sliding-window fuzzy HUD word anchoring for timed label transitions."""

from __future__ import annotations

from dataclasses import dataclass
import difflib
import re
import unicodedata
from typing import Any

from .grid_runtime import ResolvedConfig, load_config
from .rebalancer import WordToken

_NORM_RE = re.compile(r"[\W_]+", re.UNICODE)


@dataclass(frozen=True)
class HudLabel:
    """Ordered chapter or overlay label to anchor onto spoken word timestamps."""

    label_id: str
    cue_text: str
    default_start: float = 0.0
    end: float | None = None


@dataclass(frozen=True)
class AnchoredHudEvent:
    """Resolved monotonic HUD transition event with match diagnostics."""

    label_id: str
    cue_text: str
    start: float
    end: float
    matched_text: str
    matched_index: int
    score: float
    method: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "label_id": self.label_id,
            "cue_text": self.cue_text,
            "start": self.start,
            "end": self.end,
            "matched_text": self.matched_text,
            "matched_index": self.matched_index,
            "score": self.score,
            "method": self.method,
        }


@dataclass(frozen=True)
class HudAnchorResult:
    """Collection of anchored HUD events and monotonicity diagnostics."""

    events: tuple[AnchoredHudEvent, ...]
    matched_count: int
    fallback_count: int
    monotonic: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_count": len(self.events),
            "matched_count": self.matched_count,
            "fallback_count": self.fallback_count,
            "monotonic": self.monotonic,
            "events": [event.to_dict() for event in self.events],
        }


def _norm_tokens(text: str) -> list[str]:
    return [
        tok
        for tok in (
            _NORM_RE.sub("", unicodedata.normalize("NFKC", part).casefold())
            for part in text.split()
        )
        if tok
    ]


def _score_window(
    cue_tokens: list[str],
    window_tokens: list[str],
    offset_from_cursor: int,
    seq_weight: float,
    overlap_weight: float,
    distance_penalty: float,
) -> float:
    cue_str = " ".join(cue_tokens)
    win_str = " ".join(window_tokens)
    seq_ratio = difflib.SequenceMatcher(None, cue_str, win_str, autojunk=False).ratio()
    cue_set = set(cue_tokens)
    win_set = set(window_tokens)
    union = cue_set | win_set
    jaccard = float(len(cue_set & win_set)) / float(len(union)) if union else 0.0
    blended = (seq_weight * seq_ratio) + (overlap_weight * jaccard)
    penalty = distance_penalty * float(max(0, offset_from_cursor))
    return max(0.0, blended - penalty)


def anchor_hud_labels(
    labels: list[HudLabel] | tuple[HudLabel, ...],
    words: list[WordToken] | tuple[WordToken, ...],
    config: ResolvedConfig | None = None,
    total_duration_sec: float | None = None,
) -> HudAnchorResult:
    """Anchor ordered HUD labels monotonically onto spoken word timestamps."""
    cfg = config or load_config()
    hud_cfg = cfg.const("hud_anchor")
    max_window_words = int(cfg.param("hud_window_words"))
    min_score = float(cfg.param("hud_min_fuzzy_score"))
    seq_weight = float(hud_cfg["seq_similarity_weight"])
    overlap_weight = float(hud_cfg["token_overlap_weight"])
    distance_penalty = float(hud_cfg["distance_penalty_per_word"])
    length_slack = int(hud_cfg["window_length_slack"])
    min_step = float(hud_cfg["min_hud_step_sec"])
    transition_gap = float(hud_cfg["hud_transition_gap_sec"])
    exact_threshold = float(hud_cfg["exact_score_threshold"])
    precision = int(cfg.const("time_precision"))
    ratio_precision = int(cfg.const("ratio_precision"))

    ordered_words = sorted(words, key=lambda word: (word.start, word.end))
    word_norms = [
        _NORM_RE.sub("", unicodedata.normalize("NFKC", word.text).casefold())
        for word in ordered_words
    ]
    timeline_end = (
        float(total_duration_sec)
        if total_duration_sec is not None
        else (ordered_words[-1].end if ordered_words else 0.0)
    )

    prelim: list[dict[str, Any]] = []
    cursor = 0
    prev_start: float | None = None
    matched_count = 0
    fallback_count = 0

    for label in labels:
        cue_tokens = _norm_tokens(label.cue_text)
        best_score = -1.0
        best_start_idx = -1
        best_end_idx = -1
        best_matched_text = ""

        if cue_tokens and cursor < len(ordered_words):
            search_end = min(len(ordered_words), cursor + max_window_words)
            min_len = max(1, len(cue_tokens) - length_slack)
            max_len = len(cue_tokens) + length_slack
            for start_idx in range(cursor, search_end):
                max_slice_end = min(len(ordered_words), start_idx + max_len)
                for end_idx in range(start_idx + min_len, max_slice_end + 1):
                    win_norms = [tok for tok in word_norms[start_idx:end_idx] if tok]
                    if not win_norms:
                        continue
                    score = _score_window(
                        cue_tokens=cue_tokens,
                        window_tokens=win_norms,
                        offset_from_cursor=start_idx - cursor,
                        seq_weight=seq_weight,
                        overlap_weight=overlap_weight,
                        distance_penalty=distance_penalty,
                    )
                    if score > best_score:
                        best_score = score
                        best_start_idx = start_idx
                        best_end_idx = end_idx
                        best_matched_text = " ".join(
                            item.text for item in ordered_words[start_idx:end_idx]
                        )

        if best_start_idx >= 0 and best_score >= min_score:
            anchor_start = max(0.0, float(ordered_words[best_start_idx].start))
            if prev_start is not None and anchor_start < prev_start + min_step:
                anchor_start = prev_start + min_step
            cursor = best_end_idx
            method = "exact" if best_score >= exact_threshold else "fuzzy_window"
            matched_count += 1
            prelim.append(
                {
                    "label": label,
                    "start": round(anchor_start, precision),
                    "matched_text": best_matched_text,
                    "matched_index": best_start_idx,
                    "score": round(min(1.0, best_score), ratio_precision),
                    "method": method,
                }
            )
            prev_start = anchor_start
        else:
            fallback_start = max(0.0, float(label.default_start))
            if prev_start is not None and fallback_start < prev_start + min_step:
                fallback_start = prev_start + min_step
            fallback_count += 1
            prelim.append(
                {
                    "label": label,
                    "start": round(fallback_start, precision),
                    "matched_text": "",
                    "matched_index": -1,
                    "score": 0.0,
                    "method": "fallback_default",
                }
            )
            prev_start = fallback_start

    events: list[AnchoredHudEvent] = []
    for idx, entry in enumerate(prelim):
        label = entry["label"]
        start_val = float(entry["start"])
        if label.end is not None:
            end_val = max(start_val + min_step, float(label.end))
        elif idx + 1 < len(prelim):
            nxt_start = float(prelim[idx + 1]["start"])
            end_val = max(start_val + min_step, nxt_start - transition_gap)
        else:
            end_val = max(start_val + min_step, timeline_end)
        events.append(
            AnchoredHudEvent(
                label_id=label.label_id,
                cue_text=label.cue_text,
                start=round(start_val, precision),
                end=round(end_val, precision),
                matched_text=str(entry["matched_text"]),
                matched_index=int(entry["matched_index"]),
                score=float(entry["score"]),
                method=str(entry["method"]),
            )
        )

    monotonic = all(
        events[idx - 1].start <= events[idx].start for idx in range(1, len(events))
    )
    return HudAnchorResult(
        events=tuple(events),
        matched_count=matched_count,
        fallback_count=fallback_count,
        monotonic=monotonic,
    )
