"""Orphan-free karaoke cue rebalancer with strictly ordered disjoint intervals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .grid_runtime import ResolvedConfig, load_config


@dataclass(frozen=True)
class WordToken:
    """Single timed word token."""

    text: str
    start: float
    end: float
    speaker: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "start": self.start,
            "end": self.end,
            "speaker": self.speaker,
        }


@dataclass(frozen=True)
class CaptionCue:
    """Ordered subtitle cue holding one or more timed word tokens."""

    cue_id: int
    words: tuple[WordToken, ...]
    start: float
    end: float
    speaker: str = ""

    @property
    def text(self) -> str:
        return " ".join(word.text for word in self.words)

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def word_count(self) -> int:
        return len(self.words)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cue_id": self.cue_id,
            "start": self.start,
            "end": self.end,
            "duration": self.duration,
            "speaker": self.speaker,
            "text": self.text,
            "words": [word.to_dict() for word in self.words],
        }


@dataclass(frozen=True)
class RebalanceReport:
    """Output of orphan-free cue rebalancing plus invariant verification."""

    cues: tuple[CaptionCue, ...]
    operations: tuple[str, ...]
    orphans_before: int
    orphans_after: int
    invariants_ok: bool
    violations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "cue_count": len(self.cues),
            "orphans_before": self.orphans_before,
            "orphans_after": self.orphans_after,
            "invariants_ok": self.invariants_ok,
            "violations": list(self.violations),
            "operations": list(self.operations),
            "cues": [cue.to_dict() for cue in self.cues],
        }


def _cue_text_len(words: list[WordToken]) -> int:
    return len(" ".join(word.text for word in words))


def _same_speaker(left: str, right: str) -> bool:
    if not left or not right:
        return True
    return left == right


def _merged_speaker(left: str, right: str) -> str:
    return left if left else right


def _ends_terminal_punct(text: str, terminal_chars: str) -> bool:
    stripped = text.strip()
    return bool(stripped) and stripped[-1] in terminal_chars


def _normalize_word(word: WordToken, min_word_span: float, precision: int) -> WordToken:
    start = max(0.0, float(word.start))
    end = float(word.end)
    if end <= start:
        end = start + min_word_span
    return WordToken(
        text=word.text.strip(),
        start=round(start, precision),
        end=round(end, precision),
        speaker=word.speaker.strip(),
    )


def _count_single_word_orphans(cues: list[dict[str, Any]], min_words: int) -> int:
    if len(cues) <= 1:
        return 0
    count = 0
    for idx, cue in enumerate(cues):
        if len(cue["words"]) >= min_words:
            continue
        has_left = idx > 0 and _same_speaker(cues[idx - 1]["speaker"], cue["speaker"])
        has_right = idx + 1 < len(cues) and _same_speaker(cue["speaker"], cues[idx + 1]["speaker"])
        if has_left or has_right:
            count += 1
    return count


def _choose_split_index(
    words: list[WordToken],
    min_words: int,
    terminal_chars: str,
    clause_chars: str,
    dangling_words: set[str],
    half_factor: float,
) -> int | None:
    n = len(words)
    low = max(1, min_words)
    high = n - low
    if low > high:
        if n > 1:
            return int(round(float(n) * half_factor))
        return None
    midpoint = float(n) * half_factor
    best_idx: int | None = None
    best_score: float | None = None
    for idx in range(low, high + 1):
        left_last = words[idx - 1].text.strip()
        left_norm = left_last.lower().rstrip(".,;:!?\"')")
        distance_penalty = abs(float(idx) - midpoint)
        score = -distance_penalty
        if left_last and left_last[-1] in terminal_chars:
            score += float(n)
        elif left_last and left_last[-1] in clause_chars:
            score += float(n) * half_factor
        if left_norm in dangling_words:
            score -= float(n) * half_factor
        if best_score is None or score > best_score:
            best_score = score
            best_idx = idx
    return best_idx


def _rebuild_cue_bounds(cue: dict[str, Any], min_word_span: float, precision: int) -> None:
    words: list[WordToken] = cue["words"]
    if not words:
        return
    start = min(float(cue["start"]), float(words[0].start))
    end = max(float(cue["end"]), float(words[-1].end))
    start = max(0.0, start)
    if end <= start:
        end = start + min_word_span
    cue["start"] = round(start, precision)
    cue["end"] = round(end, precision)


def _sync_bounds_from_words(cue: dict[str, Any], min_word_span: float, precision: int) -> None:
    words: list[WordToken] = cue["words"]
    if not words:
        return
    start = max(0.0, float(words[0].start))
    end = float(words[-1].end)
    if end <= start:
        end = start + min_word_span
    cue["start"] = round(start, precision)
    cue["end"] = round(end, precision)


def _merge_pair(
    left: dict[str, Any],
    right: dict[str, Any],
    min_word_span: float,
    precision: int,
) -> dict[str, Any]:
    merged_words = list(left["words"]) + list(right["words"])
    merged_start = max(0.0, min(float(left["start"]), float(right["start"])))
    merged_end = max(float(left["end"]), float(right["end"]))
    if merged_end <= merged_start:
        merged_end = merged_start + min_word_span
    return {
        "words": merged_words,
        "start": round(merged_start, precision),
        "end": round(merged_end, precision),
        "speaker": _merged_speaker(left["speaker"], right["speaker"]),
    }


def _rebalance_mutable(
    raw_cues: list[dict[str, Any]],
    cfg: ResolvedConfig,
) -> tuple[list[dict[str, Any]], list[str]]:
    min_words = int(cfg.param("min_words_per_cue"))
    max_words = int(cfg.param("max_words_per_cue"))
    max_chars = int(cfg.param("max_cue_chars"))
    min_dur = float(cfg.param("min_cue_duration_sec"))
    max_dur = float(cfg.param("max_cue_duration_sec"))
    min_gap = float(cfg.param("min_cue_gap_sec"))
    max_expand = float(cfg.param("max_expand_duration_sec"))
    forbid_orphan = bool(cfg.param("forbid_single_word_orphan"))
    min_word_span = float(cfg.const("min_word_span_sec"))
    max_passes = int(cfg.const("max_rebalance_passes"))
    overflow_words = int(cfg.const("orphan_overflow_words"))
    slack_chars = int(cfg.const("orphan_slack_chars"))
    precision = int(cfg.const("time_precision"))
    half_factor = float(cfg.const("half_factor"))
    align_cfg = cfg.const("alignment")
    terminal_chars = str(align_cfg["terminal_punct_chars"])
    clause_chars = str(align_cfg["clause_punct_chars"])
    dangling_words = {str(item).lower() for item in cfg.const("dangling_words")}

    operations: list[str] = []
    working: list[dict[str, Any]] = []
    for item in raw_cues:
        words = [
            _normalize_word(word, min_word_span, precision)
            for word in item["words"]
            if word.text.strip()
        ]
        if not words:
            continue
        words.sort(key=lambda w: (w.start, w.end))
        start = max(0.0, min(float(item["start"]), words[0].start))
        end = max(float(item["end"]), words[-1].end)
        if end <= start:
            end = start + min_word_span
        working.append(
            {
                "words": words,
                "start": round(start, precision),
                "end": round(end, precision),
                "speaker": str(item.get("speaker", "")).strip(),
            }
        )
    working.sort(key=lambda cue: (cue["start"], cue["end"]))

    # Pass A: Split clearly oversized cues first while avoiding single-word halves.
    pass_num = 0
    while pass_num < max_passes:
        pass_num += 1
        changed = False
        next_working: list[dict[str, Any]] = []
        for cue in working:
            words = cue["words"]
            duration = cue["end"] - cue["start"]
            needs_split = len(words) > max_words or (
                duration > max_dur and len(words) > min_words
            )
            if needs_split:
                split_idx = _choose_split_index(
                    words=words,
                    min_words=min_words,
                    terminal_chars=terminal_chars,
                    clause_chars=clause_chars,
                    dangling_words=dangling_words,
                    half_factor=half_factor,
                )
                if split_idx is not None and split_idx > 0 and split_idx < len(words):
                    left_words = words[:split_idx]
                    right_words = words[split_idx:]
                    left_cue = {
                        "words": left_words,
                        "start": cue["start"],
                        "end": left_words[-1].end,
                        "speaker": cue["speaker"],
                    }
                    right_cue = {
                        "words": right_words,
                        "start": right_words[0].start,
                        "end": cue["end"],
                        "speaker": cue["speaker"],
                    }
                    _sync_bounds_from_words(left_cue, min_word_span, precision)
                    _sync_bounds_from_words(right_cue, min_word_span, precision)
                    next_working.append(left_cue)
                    next_working.append(right_cue)
                    operations.append("split")
                    changed = True
                    continue
            next_working.append(cue)
        working = next_working
        if not changed:
            break

    # Pass B: Eliminate single-word orphan flashes via merge, steal, or relaxed merge.
    if forbid_orphan:
        pass_num = 0
        while pass_num < max_passes:
            pass_num += 1
            changed = False
            idx = 0
            while idx < len(working):
                cue = working[idx]
                if len(cue["words"]) >= min_words or len(working) <= 1:
                    idx += 1
                    continue

                left = working[idx - 1] if idx > 0 else None
                right = working[idx + 1] if idx + 1 < len(working) else None
                can_left = left is not None and _same_speaker(left["speaker"], cue["speaker"])
                can_right = right is not None and _same_speaker(cue["speaker"], right["speaker"])

                if can_left and left is not None:
                    comb_words = list(left["words"]) + list(cue["words"])
                    if (
                        len(comb_words) <= max_words
                        and _cue_text_len(comb_words) <= max_chars
                    ):
                        working[idx - 1] = _merge_pair(left, cue, min_word_span, precision)
                        working.pop(idx)
                        operations.append("merge_left")
                        changed = True
                        continue

                if can_right and right is not None:
                    comb_words = list(cue["words"]) + list(right["words"])
                    if (
                        len(comb_words) <= max_words
                        and _cue_text_len(comb_words) <= max_chars
                    ):
                        working[idx] = _merge_pair(cue, right, min_word_span, precision)
                        working.pop(idx + 1)
                        operations.append("merge_right")
                        changed = True
                        continue

                if can_left and left is not None and len(left["words"]) > min_words:
                    stolen = left["words"].pop()
                    cue["words"].insert(0, stolen)
                    _sync_bounds_from_words(left, min_word_span, precision)
                    _sync_bounds_from_words(cue, min_word_span, precision)
                    operations.append("steal_left")
                    changed = True
                    continue

                if can_right and right is not None and len(right["words"]) > min_words:
                    stolen = right["words"].pop(0)
                    cue["words"].append(stolen)
                    _sync_bounds_from_words(cue, min_word_span, precision)
                    _sync_bounds_from_words(right, min_word_span, precision)
                    operations.append("steal_right")
                    changed = True
                    continue

                if can_left and left is not None:
                    comb_words = list(left["words"]) + list(cue["words"])
                    if (
                        len(comb_words) <= max_words + overflow_words
                        and _cue_text_len(comb_words) <= max_chars + slack_chars
                    ):
                        working[idx - 1] = _merge_pair(left, cue, min_word_span, precision)
                        working.pop(idx)
                        operations.append("merge_left_relaxed")
                        changed = True
                        continue

                if can_right and right is not None:
                    comb_words = list(cue["words"]) + list(right["words"])
                    if (
                        len(comb_words) <= max_words + overflow_words
                        and _cue_text_len(comb_words) <= max_chars + slack_chars
                    ):
                        working[idx] = _merge_pair(cue, right, min_word_span, precision)
                        working.pop(idx + 1)
                        operations.append("merge_right_relaxed")
                        changed = True
                        continue

                if can_left and left is not None:
                    working[idx - 1] = _merge_pair(left, cue, min_word_span, precision)
                    working.pop(idx)
                    operations.append("merge_left_forced")
                    changed = True
                    continue

                if can_right and right is not None:
                    working[idx] = _merge_pair(cue, right, min_word_span, precision)
                    working.pop(idx + 1)
                    operations.append("merge_right_forced")
                    changed = True
                    continue

                idx += 1
            if not changed:
                break

    # Pass C: Enforce strict disjoint ordering by shrinking overlapping boundaries.
    for idx in range(1, len(working)):
        prev = working[idx - 1]
        curr = working[idx]
        min_next_start = prev["end"] + min_gap
        if curr["start"] < min_next_start:
            mid = (prev["end"] + curr["start"]) * half_factor
            target_prev_end = max(prev["start"] + min_word_span, mid - (min_gap * half_factor))
            target_curr_start = max(
                target_prev_end + min_gap,
                min(curr["end"] - min_word_span, mid + (min_gap * half_factor)),
            )
            if target_curr_start <= target_prev_end + min_gap:
                target_prev_end = prev["start"] + min_word_span
                target_curr_start = max(curr["start"], target_prev_end + min_gap)
                if curr["end"] <= target_curr_start:
                    curr["end"] = target_curr_start + min_word_span
            prev["end"] = round(target_prev_end, precision)
            curr["start"] = round(target_curr_start, precision)
            if curr["end"] <= curr["start"]:
                curr["end"] = round(curr["start"] + min_word_span, precision)
            operations.append("shrink_overlap")

    # Pass D: Expand short cues into adjacent silence without violating disjoint intervals.
    for idx, cue in enumerate(working):
        duration = cue["end"] - cue["start"]
        if duration >= min_dur:
            continue
        deficit = min(max_expand, min_dur - duration)
        right_limit = (
            working[idx + 1]["start"] - min_gap
            if idx + 1 < len(working)
            else cue["end"] + deficit
        )
        add_right = max(0.0, min(deficit, right_limit - cue["end"]))
        if add_right > 0.0:
            cue["end"] = round(cue["end"] + add_right, precision)
            deficit -= add_right
            operations.append("expand_right")
        if deficit > 0.0:
            left_limit = (
                working[idx - 1]["end"] + min_gap if idx > 0 else 0.0
            )
            add_left = max(0.0, min(deficit, cue["start"] - left_limit))
            if add_left > 0.0:
                cue["start"] = round(max(0.0, cue["start"] - add_left), precision)
                operations.append("expand_left")

    # Final rounding safety pass guaranteeing strict monotonic non-overlapping cues.
    for idx in range(len(working)):
        cue = working[idx]
        cue["start"] = round(max(0.0, float(cue["start"])), precision)
        cue["end"] = round(max(cue["start"] + min_word_span, float(cue["end"])), precision)
        if idx > 0:
            prev = working[idx - 1]
            floor_start = round(prev["end"] + min_gap, precision)
            if cue["start"] < floor_start:
                cue["start"] = floor_start
            if cue["end"] <= cue["start"]:
                cue["end"] = round(cue["start"] + min_word_span, precision)

    return working, operations


def validate_cue_invariants(
    cues: tuple[CaptionCue, ...] | list[CaptionCue],
    config: ResolvedConfig | None = None,
) -> list[str]:
    """Validate strictly ordered disjoint intervals, positive durations, and orphan absence."""
    cfg = config or load_config()
    min_words = int(cfg.param("min_words_per_cue"))
    min_gap = float(cfg.param("min_cue_gap_sec"))
    forbid_orphan = bool(cfg.param("forbid_single_word_orphan"))
    eps = float(cfg.const("overlap_epsilon_sec"))

    violations: list[str] = []
    for idx, cue in enumerate(cues):
        if cue.start < -eps:
            violations.append(f"Cue {cue.cue_id} starts before zero ({cue.start}).")
        if cue.end <= cue.start:
            violations.append(f"Cue {cue.cue_id} has non-positive duration ({cue.start}..{cue.end}).")
        if cue.word_count == 0:
            violations.append(f"Cue {cue.cue_id} has no words.")
        if idx > 0:
            prev = cues[idx - 1]
            if cue.start < prev.end - eps:
                violations.append(
                    f"Cue {cue.cue_id} overlaps cue {prev.cue_id} ({cue.start} < {prev.end})."
                )
            elif min_gap > 0.0 and cue.start < prev.end + min_gap - eps:
                violations.append(
                    f"Cue {cue.cue_id} gap below min_cue_gap_sec ({cue.start - prev.end} < {min_gap})."
                )
        if forbid_orphan and len(cues) > 1 and cue.word_count < min_words:
            has_left = idx > 0 and _same_speaker(cues[idx - 1].speaker, cue.speaker)
            has_right = idx + 1 < len(cues) and _same_speaker(cue.speaker, cues[idx + 1].speaker)
            if has_left or has_right:
                violations.append(
                    f"Cue {cue.cue_id} is an orphan with {cue.word_count} word(s)."
                )
    return violations


def rebalance_cues(
    cues: list[CaptionCue] | tuple[CaptionCue, ...],
    config: ResolvedConfig | None = None,
) -> RebalanceReport:
    """Rebalance existing caption cues to eliminate single-word orphan flashes."""
    cfg = config or load_config()
    min_words = int(cfg.param("min_words_per_cue"))
    raw = [
        {
            "words": list(cue.words),
            "start": cue.start,
            "end": cue.end,
            "speaker": cue.speaker,
        }
        for cue in cues
        if cue.words
    ]
    orphans_before = _count_single_word_orphans(raw, min_words)
    rebalanced, operations = _rebalance_mutable(raw, cfg)
    orphans_after = _count_single_word_orphans(rebalanced, min_words)

    out_cues: list[CaptionCue] = []
    for idx, item in enumerate(rebalanced, start=1):
        out_cues.append(
            CaptionCue(
                cue_id=idx,
                words=tuple(item["words"]),
                start=float(item["start"]),
                end=float(item["end"]),
                speaker=str(item["speaker"]),
            )
        )
    cue_tuple = tuple(out_cues)
    violations = tuple(validate_cue_invariants(cue_tuple, cfg))
    return RebalanceReport(
        cues=cue_tuple,
        operations=tuple(operations),
        orphans_before=orphans_before,
        orphans_after=orphans_after,
        invariants_ok=len(violations) == 0,
        violations=violations,
    )


def chunk_and_rebalance_words(
    words: list[WordToken] | tuple[WordToken, ...],
    config: ResolvedConfig | None = None,
) -> RebalanceReport:
    """Group a timed word stream into cues and run orphan-free rebalancing."""
    cfg = config or load_config()
    target_words = int(cfg.param("target_words_per_cue"))
    max_words = int(cfg.param("max_words_per_cue"))
    max_chars = int(cfg.param("max_cue_chars"))
    break_terminal = bool(cfg.param("break_on_terminal_punct"))
    min_word_span = float(cfg.const("min_word_span_sec"))
    precision = int(cfg.const("time_precision"))
    terminal_chars = str(cfg.const("alignment")["terminal_punct_chars"])
    dangling_words = {str(item).lower() for item in cfg.const("dangling_words")}

    cleaned = [
        _normalize_word(word, min_word_span, precision)
        for word in words
        if word.text.strip()
    ]
    cleaned.sort(key=lambda word: (word.start, word.end))
    if not cleaned:
        return RebalanceReport(
            cues=(),
            operations=(),
            orphans_before=0,
            orphans_after=0,
            invariants_ok=True,
            violations=(),
        )

    initial_cues: list[CaptionCue] = []
    bucket: list[WordToken] = []
    for word in cleaned:
        if bucket:
            speaker_changed = not _same_speaker(bucket[-1].speaker, word.speaker)
            candidate_len = _cue_text_len(bucket + [word])
            if speaker_changed or len(bucket) >= max_words or candidate_len > max_chars:
                initial_cues.append(
                    CaptionCue(
                        cue_id=len(initial_cues) + 1,
                        words=tuple(bucket),
                        start=bucket[0].start,
                        end=bucket[-1].end,
                        speaker=bucket[0].speaker,
                    )
                )
                bucket = []
        bucket.append(word)
        last_norm = word.text.lower().rstrip(".,;:!?\"')")
        hit_terminal = break_terminal and _ends_terminal_punct(word.text, terminal_chars)
        hit_target = len(bucket) >= target_words and last_norm not in dangling_words
        if hit_terminal or hit_target:
            initial_cues.append(
                CaptionCue(
                    cue_id=len(initial_cues) + 1,
                    words=tuple(bucket),
                    start=bucket[0].start,
                    end=bucket[-1].end,
                    speaker=bucket[0].speaker,
                )
            )
            bucket = []

    if bucket:
        initial_cues.append(
            CaptionCue(
                cue_id=len(initial_cues) + 1,
                words=tuple(bucket),
                start=bucket[0].start,
                end=bucket[-1].end,
                speaker=bucket[0].speaker,
            )
        )

    return rebalance_cues(initial_cues, cfg)
