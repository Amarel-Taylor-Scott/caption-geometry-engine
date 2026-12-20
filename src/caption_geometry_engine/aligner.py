"""Exact-script proportional chunk-to-word timing mapper and fallback timing ladder."""

from __future__ import annotations

from dataclasses import dataclass
import difflib
import re
import unicodedata
from typing import Any

from .grid_runtime import ResolvedConfig, load_config
from .rebalancer import WordToken

_ALNUM_RE = re.compile(r"[\W_]+", re.UNICODE)


@dataclass(frozen=True)
class AsrWord:
    """Raw word timestamp emitted by a speech recognizer."""

    word: str
    start: float
    end: float
    confidence: float = 1.0


@dataclass(frozen=True)
class AlignedWord:
    """Exact written script token paired with monotonic timing provenance."""

    text: str
    start: float
    end: float
    source: str
    confidence: float = 1.0

    def to_word_token(self, speaker: str = "") -> WordToken:
        return WordToken(text=self.text, start=self.start, end=self.end, speaker=speaker)

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "start": self.start,
            "end": self.end,
            "source": self.source,
            "confidence": self.confidence,
        }


@dataclass(frozen=True)
class AlignmentResult:
    """Aligned exact-script tokens with method and coverage diagnostics."""

    words: tuple[AlignedWord, ...]
    method: str
    asr_coverage_ratio: float
    matched_chunks: int
    fallback_spans: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "word_count": len(self.words),
            "asr_coverage_ratio": self.asr_coverage_ratio,
            "matched_chunks": self.matched_chunks,
            "fallback_spans": self.fallback_spans,
            "words": [word.to_dict() for word in self.words],
        }


def _normalize_token(text: str) -> str:
    return _ALNUM_RE.sub("", unicodedata.normalize("NFKC", text).casefold())


def _tokenize_script(script_text: str) -> list[str]:
    return [tok for tok in script_text.split() if tok.strip()]


def _punct_weight(token: str, align_cfg: dict[str, Any]) -> float:
    base_char_w = float(align_cfg["base_char_weight"])
    min_word_w = float(align_cfg["min_word_weight"])
    term_w = float(align_cfg["terminal_punct_weight"])
    clause_w = float(align_cfg["clause_punct_weight"])
    minor_w = float(align_cfg["minor_punct_weight"])
    term_chars = str(align_cfg["terminal_punct_chars"])
    clause_chars = str(align_cfg["clause_punct_chars"])
    minor_chars = str(align_cfg["minor_punct_chars"])

    norm = _normalize_token(token)
    char_count = max(1, len(norm))
    weight = max(min_word_w, float(char_count) * base_char_w)

    stripped = token.strip()
    if stripped:
        tail = stripped[-1]
        if tail in term_chars:
            weight += term_w
        elif tail in clause_chars:
            weight += clause_w
        for ch in stripped:
            if ch in minor_chars:
                weight += minor_w
    return weight


def _distribute_span(
    tokens: list[str],
    start_sec: float,
    end_sec: float,
    source: str,
    confidence: float,
    align_cfg: dict[str, Any],
    min_word_span: float,
    precision: int,
) -> list[AlignedWord]:
    if not tokens:
        return []
    safe_start = max(0.0, float(start_sec))
    safe_end = max(safe_start + (min_word_span * float(len(tokens))), float(end_sec))
    total_span = safe_end - safe_start
    weights = [_punct_weight(tok, align_cfg) for tok in tokens]
    total_weight = sum(weights)
    if total_weight <= 0.0:
        weights = [1.0 for _ in tokens]
        total_weight = float(len(tokens))

    out: list[AlignedWord] = []
    cursor = safe_start
    for idx, (tok, weight) in enumerate(zip(tokens, weights)):
        if idx == len(tokens) - 1:
            word_end = safe_end
        else:
            share = total_span * (weight / total_weight)
            word_end = cursor + max(min_word_span, share)
            remaining = len(tokens) - idx - 1
            max_end = safe_end - (min_word_span * float(remaining))
            word_end = min(max_end, word_end)
            if word_end <= cursor:
                word_end = cursor + min_word_span
        out.append(
            AlignedWord(
                text=tok,
                start=round(cursor, precision),
                end=round(word_end, precision),
                source=source,
                confidence=round(confidence, int(precision)),
            )
        )
        cursor = word_end
    return out


def _apply_gap_hold_and_breathing(
    words: list[AlignedWord],
    gap_hold_max: float,
    breathing_room: float,
    min_word_span: float,
    precision: int,
) -> list[AlignedWord]:
    if not words:
        return []
    result = list(words)
    for idx in range(len(result) - 1):
        curr = result[idx]
        nxt = result[idx + 1]
        gap = nxt.start - curr.end
        if gap > 0.0:
            if gap <= gap_hold_max:
                held_end = min(nxt.start - breathing_room, curr.end + gap_hold_max)
                new_end = max(curr.end, held_end)
                if new_end <= nxt.start:
                    result[idx] = AlignedWord(
                        text=curr.text,
                        start=curr.start,
                        end=round(new_end, precision),
                        source=curr.source,
                        confidence=curr.confidence,
                    )
        elif gap < 0.0:
            adj_start = curr.end
            adj_end = max(adj_start + min_word_span, nxt.end)
            result[idx + 1] = AlignedWord(
                text=nxt.text,
                start=round(adj_start, precision),
                end=round(adj_end, precision),
                source=nxt.source,
                confidence=nxt.confidence,
            )
    return result


def fallback_punct_weighted_align(
    script_text: str,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    config: ResolvedConfig | None = None,
) -> AlignmentResult:
    """Punctuation-weighted character-count timing fallback when ASR words are absent."""
    cfg = config or load_config()
    align_cfg = cfg.const("alignment")
    min_word_span = float(cfg.const("min_word_span_sec"))
    precision = int(cfg.const("time_precision"))
    gap_hold = float(cfg.param("gap_hold_max_sec"))
    breathing = float(cfg.param("breathing_room_sec"))

    tokens = _tokenize_script(script_text)
    if not tokens:
        return AlignmentResult(
            words=(),
            method="fallback_punct_weighted",
            asr_coverage_ratio=0.0,
            matched_chunks=0,
            fallback_spans=0,
        )

    safe_start = max(0.0, float(start_sec))
    if end_sec is None or float(end_sec) <= safe_start:
        wps = float(align_cfg["default_span_words_per_sec"])
        min_default = float(align_cfg["min_default_word_sec"])
        est_span = max(float(len(tokens)) * min_default, float(len(tokens)) / wps)
        safe_end = safe_start + est_span
    else:
        safe_end = float(end_sec)

    has_alnum = any(bool(_normalize_token(tok)) for tok in tokens)
    method = "fallback_punct_weighted" if has_alnum else "fallback_uniform"
    distributed = _distribute_span(
        tokens=tokens,
        start_sec=safe_start,
        end_sec=safe_end,
        source=method,
        confidence=0.0,
        align_cfg=align_cfg,
        min_word_span=min_word_span,
        precision=precision,
    )
    final_words = _apply_gap_hold_and_breathing(
        words=distributed,
        gap_hold_max=gap_hold,
        breathing_room=breathing,
        min_word_span=min_word_span,
        precision=precision,
    )
    return AlignmentResult(
        words=tuple(final_words),
        method=method,
        asr_coverage_ratio=0.0,
        matched_chunks=0,
        fallback_spans=1,
    )


def _mean_confidence(asr_slice: list[AsrWord]) -> float:
    if not asr_slice:
        return 0.0
    return sum(float(word.confidence) for word in asr_slice) / float(len(asr_slice))


def _resolve_replace_chunk(
    script_slice: list[str],
    asr_slice: list[AsrWord],
    align_cfg: dict[str, Any],
    min_word_span: float,
    precision: int,
) -> tuple[list[AlignedWord], bool]:
    script_joined = "".join(_normalize_token(tok) for tok in script_slice)
    asr_joined = "".join(_normalize_token(word.word) for word in asr_slice)
    span_start = float(asr_slice[0].start)
    span_end = float(asr_slice[-1].end)
    avg_conf = _mean_confidence(asr_slice)
    if script_joined and script_joined == asr_joined:
        return (
            _distribute_span(
                tokens=script_slice,
                start_sec=span_start,
                end_sec=span_end,
                source="asr_chunk_proportional",
                confidence=avg_conf,
                align_cfg=align_cfg,
                min_word_span=min_word_span,
                precision=precision,
            ),
            True,
        )

    # Attempt greedy cumulative-norm prefix partitioning to capture partial merges/splits.
    max_lookahead = int(align_cfg["sub_chunk_max_lookahead"])
    s_idx = 0
    a_idx = 0
    matched_any = False
    collected: list[AlignedWord] = []
    while s_idx < len(script_slice) and a_idx < len(asr_slice):
        s_acc = ""
        found_pair: tuple[int, int] | None = None
        for s_end in range(s_idx + 1, min(len(script_slice), s_idx + max_lookahead) + 1):
            s_acc += _normalize_token(script_slice[s_end - 1])
            if not s_acc:
                continue
            a_acc = ""
            for a_end in range(a_idx + 1, min(len(asr_slice), a_idx + max_lookahead) + 1):
                a_acc += _normalize_token(asr_slice[a_end - 1].word)
                if s_acc == a_acc:
                    found_pair = (s_end, a_end)
                    break
            if found_pair is not None:
                break
        if found_pair is not None:
            s_end, a_end = found_pair
            sub_asr = asr_slice[a_idx:a_end]
            collected.extend(
                _distribute_span(
                    tokens=script_slice[s_idx:s_end],
                    start_sec=sub_asr[0].start,
                    end_sec=sub_asr[-1].end,
                    source="asr_chunk_proportional",
                    confidence=_mean_confidence(sub_asr),
                    align_cfg=align_cfg,
                    min_word_span=min_word_span,
                    precision=precision,
                )
            )
            matched_any = True
            s_idx = s_end
            a_idx = a_end
        else:
            break

    if matched_any and s_idx < len(script_slice):
        rem_start = float(asr_slice[a_idx].start) if a_idx < len(asr_slice) else collected[-1].end
        rem_end = float(asr_slice[-1].end)
        collected.extend(
            _distribute_span(
                tokens=script_slice[s_idx:],
                start_sec=rem_start,
                end_sec=rem_end,
                source="asr_chunk_proportional",
                confidence=avg_conf,
                align_cfg=align_cfg,
                min_word_span=min_word_span,
                precision=precision,
            )
        )
        return collected, True

    if matched_any:
        return collected, True

    return (
        _distribute_span(
            tokens=script_slice,
            start_sec=span_start,
            end_sec=span_end,
            source="asr_chunk_proportional",
            confidence=avg_conf,
            align_cfg=align_cfg,
            min_word_span=min_word_span,
            precision=precision,
        ),
        False,
    )


def align_script_to_asr(
    script_text: str,
    asr_words: list[AsrWord] | tuple[AsrWord, ...],
    config: ResolvedConfig | None = None,
    span_start: float = 0.0,
    span_end: float | None = None,
) -> AlignmentResult:
    """Align exact written script tokens onto ASR timings with merge/split recovery."""
    cfg = config or load_config()
    align_cfg = cfg.const("alignment")
    min_word_span = float(cfg.const("min_word_span_sec"))
    precision = int(cfg.const("time_precision"))
    ratio_precision = int(cfg.const("ratio_precision"))
    gap_hold = float(cfg.param("gap_hold_max_sec"))
    breathing = float(cfg.param("breathing_room_sec"))
    min_coverage = float(cfg.param("min_asr_coverage_ratio"))

    script_tokens = _tokenize_script(script_text)
    if not script_tokens:
        return AlignmentResult(
            words=(),
            method="asr_chunk_exact",
            asr_coverage_ratio=1.0,
            matched_chunks=0,
            fallback_spans=0,
        )

    cleaned_asr: list[AsrWord] = []
    for word in asr_words:
        if not word.word.strip():
            continue
        w_start = max(0.0, float(word.start))
        w_end = max(w_start + min_word_span, float(word.end))
        cleaned_asr.append(
            AsrWord(
                word=word.word.strip(),
                start=w_start,
                end=w_end,
                confidence=float(word.confidence),
            )
        )
    cleaned_asr.sort(key=lambda word: (word.start, word.end))

    if not cleaned_asr:
        return fallback_punct_weighted_align(
            script_text=script_text,
            start_sec=span_start,
            end_sec=span_end,
            config=cfg,
        )

    global_start = max(0.0, float(span_start))
    if global_start == 0.0:
        global_start = cleaned_asr[0].start
    global_end = float(span_end) if span_end is not None else cleaned_asr[-1].end
    global_end = max(global_end, cleaned_asr[-1].end)

    script_norms = [_normalize_token(tok) for tok in script_tokens]
    asr_norms = [_normalize_token(word.word) for word in cleaned_asr]
    matcher = difflib.SequenceMatcher(None, script_norms, asr_norms, autojunk=False)
    opcodes = matcher.get_opcodes()

    aligned: list[AlignedWord | None] = [None for _ in script_tokens]
    matched_tokens = 0
    matched_chunks = 0
    fallback_spans = 0
    delete_spans: list[tuple[int, int]] = []

    for tag, s0, s1, a0, a1 in opcodes:
        if tag == "equal":
            for offset in range(s1 - s0):
                asr_item = cleaned_asr[a0 + offset]
                aligned[s0 + offset] = AlignedWord(
                    text=script_tokens[s0 + offset],
                    start=round(asr_item.start, precision),
                    end=round(asr_item.end, precision),
                    source="asr_exact",
                    confidence=round(asr_item.confidence, precision),
                )
            matched_tokens += s1 - s0
            matched_chunks += 1
        elif tag == "replace":
            chunk_words, exact_chunk = _resolve_replace_chunk(
                script_slice=script_tokens[s0:s1],
                asr_slice=cleaned_asr[a0:a1],
                align_cfg=align_cfg,
                min_word_span=min_word_span,
                precision=precision,
            )
            for offset, item in enumerate(chunk_words):
                aligned[s0 + offset] = item
            if exact_chunk:
                matched_tokens += s1 - s0
                matched_chunks += 1
            else:
                fallback_spans += 1
        elif tag == "delete":
            delete_spans.append((s0, s1))
            fallback_spans += 1

    # Interpolate any delete spans across surrounding anchor timing gaps.
    for s0, s1 in delete_spans:
        left_end = global_start
        for left_idx in range(s0 - 1, -1, -1):
            prev_word = aligned[left_idx]
            if prev_word is not None:
                left_end = prev_word.end
                break
        right_start = global_end
        for right_idx in range(s1, len(aligned)):
            next_word = aligned[right_idx]
            if next_word is not None:
                right_start = next_word.start
                break
        if right_start <= left_end:
            right_start = left_end + (min_word_span * float(s1 - s0))
        interpolated = _distribute_span(
            tokens=script_tokens[s0:s1],
            start_sec=left_end,
            end_sec=right_start,
            source="fallback_punct_weighted",
            confidence=0.0,
            align_cfg=align_cfg,
            min_word_span=min_word_span,
            precision=precision,
        )
        for offset, item in enumerate(interpolated):
            aligned[s0 + offset] = item

    coverage = round(float(matched_tokens) / float(len(script_tokens)), ratio_precision)
    if matched_tokens == 0:
        return fallback_punct_weighted_align(
            script_text=script_text,
            start_sec=global_start,
            end_sec=global_end,
            config=cfg,
        )

    concrete: list[AlignedWord] = [item for item in aligned if item is not None]
    final_words = _apply_gap_hold_and_breathing(
        words=concrete,
        gap_hold_max=gap_hold,
        breathing_room=breathing,
        min_word_span=min_word_span,
        precision=precision,
    )
    method = "asr_chunk_exact" if coverage >= min_coverage else "asr_hybrid_interpolated"
    return AlignmentResult(
        words=tuple(final_words),
        method=method,
        asr_coverage_ratio=coverage,
        matched_chunks=matched_chunks,
        fallback_spans=fallback_spans,
    )
