"""Sentence-aware, token-budgeted chunking with overlap.

Why sentences: cutting mid-sentence produces chunks whose first/last lines are
meaningless fragments, hurting both retrieval and quotation. Why per-segment:
a chunk never spans two pages/sections, so its page/section metadata is exact.
Why overlap: an answer straddling a boundary is still fully visible in one chunk.
"""

from dataclasses import dataclass

from docqa.models import Segment
from docqa.text import count_tokens, split_sentences


@dataclass(frozen=True)
class Piece:
    text: str
    page: int | None
    section: str | None


def _split_long(sentence: str, max_tokens: int) -> list[str]:
    """Hard-split an over-long sentence on word boundaries."""
    parts: list[str] = []
    cur: list[str] = []
    cur_tok = 0
    for word in sentence.split():
        n = count_tokens(word)
        if cur and cur_tok + n > max_tokens:
            parts.append(" ".join(cur))
            cur, cur_tok = [], 0
        cur.append(word)
        cur_tok += n
    if cur:
        parts.append(" ".join(cur))
    return parts


def _units(text: str, max_tokens: int) -> list[tuple[str, int]]:
    units: list[tuple[str, int]] = []
    for paragraph in text.split("\n\n"):
        for sentence in split_sentences(paragraph):
            n = count_tokens(sentence)
            if n <= max_tokens:
                units.append((sentence, n))
            else:
                units.extend((p, count_tokens(p)) for p in _split_long(sentence, max_tokens))
    return units


def chunk_segment(segment: Segment, max_tokens: int, overlap: int) -> list[Piece]:
    if overlap >= max_tokens:
        raise ValueError("overlap must be smaller than max_tokens")
    pieces: list[Piece] = []
    window: list[tuple[str, int]] = []
    fresh = 0  # sentences added since the last emit (overlap alone is not a chunk)

    def emit() -> None:
        pieces.append(Piece(" ".join(s for s, _ in window), segment.page, segment.section))

    def carry_overlap() -> None:
        kept: list[tuple[str, int]] = []
        total = 0
        for sent, n in reversed(window):
            if total + n > overlap:
                break
            kept.insert(0, (sent, n))
            total += n
        window[:] = kept

    for sentence, n in _units(segment.text, max_tokens):
        if window and sum(t for _, t in window) + n > max_tokens:
            emit()
            carry_overlap()
            fresh = 0
            while window and sum(t for _, t in window) + n > max_tokens:
                window.pop(0)
        window.append((sentence, n))
        fresh += 1
    if fresh:
        emit()
    return pieces


def chunk_segments(segments: list[Segment], max_tokens: int, overlap: int) -> list[Piece]:
    return [p for seg in segments for p in chunk_segment(seg, max_tokens, overlap)]
