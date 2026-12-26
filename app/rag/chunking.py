"""Document chunking: paragraph-aware packing with configurable overlap."""

from __future__ import annotations

import re
from dataclasses import dataclass

_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")
# Sentence pieces keep their terminator; covers CJK and ASCII punctuation.
_SENTENCE_SPLIT = re.compile(r"[^。！？.!?;；\n]+[。！？.!?;；]?|\n+")


@dataclass(frozen=True)
class ChunkConfig:
    """Chunk size knobs. Sizes are in characters, not tokens."""

    max_chars: int = 800
    overlap_chars: int = 120

    def __post_init__(self) -> None:
        if self.max_chars < 16:
            raise ValueError("max_chars must be at least 16")
        if not 0 <= self.overlap_chars < self.max_chars:
            raise ValueError("overlap_chars must be in [0, max_chars)")


def _hard_split(unit: str, config: ChunkConfig) -> list[str]:
    """Split an over-long unit into overlapping fixed-width windows."""
    step = config.max_chars - config.overlap_chars
    pieces = []
    start = 0
    while start < len(unit):
        pieces.append(unit[start : start + config.max_chars])
        if start + config.max_chars >= len(unit):
            break
        start += step
    return pieces


def _units(text: str, config: ChunkConfig) -> list[str]:
    """Break text into pieces that are each at most ``max_chars`` long."""
    units: list[str] = []
    for paragraph in _PARAGRAPH_SPLIT.split(text):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if len(paragraph) <= config.max_chars:
            units.append(paragraph)
            continue
        for sentence in _SENTENCE_SPLIT.findall(paragraph):
            sentence = sentence.strip()
            if not sentence:
                continue
            if len(sentence) <= config.max_chars:
                units.append(sentence)
            else:
                units.extend(_hard_split(sentence, config))
    return units


def _overlap_tail(chunk: str, overlap_chars: int) -> str:
    """Last ``overlap_chars`` of ``chunk``, trimmed to a word boundary."""
    if overlap_chars == 0 or not chunk:
        return ""
    tail = chunk[-overlap_chars:]
    # Avoid starting mid-word: if the cut lands inside a word and a boundary
    # exists in the first half of the tail, start after that boundary.
    cut = len(chunk) - len(tail)
    if cut > 0 and not chunk[cut - 1].isspace() and not tail[0].isspace():
        boundaries = [i for i in (tail.find(" "), tail.find("\n")) if i >= 0]
        if boundaries and min(boundaries) < len(tail) // 2:
            tail = tail[min(boundaries) + 1 :]
    return tail.strip()


def split_text(text: str, config: ChunkConfig | None = None) -> list[str]:
    """Split ``text`` into chunks of at most ``config.max_chars`` characters.

    Paragraphs are packed greedily; a paragraph longer than the limit is
    broken at sentence boundaries, and a sentence longer than the limit is
    hard-split into overlapping windows. Consecutive packed chunks share an
    overlap tail of up to ``config.overlap_chars`` so context is not lost at
    chunk boundaries. Empty or whitespace-only text yields no chunks.
    """
    config = config or ChunkConfig()
    units = _units(text, config)
    if not units:
        return []

    chunks: list[str] = []
    current = units[0]
    for unit in units[1:]:
        candidate = f"{current}\n\n{unit}"
        if len(candidate) <= config.max_chars:
            current = candidate
            continue
        chunks.append(current)
        seed = _overlap_tail(current, config.overlap_chars)
        # The seed counts towards the next chunk's budget; shrink it from the
        # left if seed + unit would overflow.
        room = config.max_chars - len(unit) - 2
        if room <= 0:
            seed = ""
        elif len(seed) > room:
            seed = seed[-room:].strip()
        current = f"{seed}\n\n{unit}" if seed else unit
    chunks.append(current)
    return chunks
