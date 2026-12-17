"""STEP 2 - CHUNK: cut long text into small overlapping pieces.

Why: an embedding squeezes a text into one vector. A whole chapter in one vector is a blur,
and a single sentence lacks context. About a paragraph or two works well.
The overlap keeps a fact findable when it falls across a cut.
"""
import re

from . import config


def split_text(text: str, size: int | None = None, overlap: int | None = None) -> list[str]:
    size = size or config.CHUNK_SIZE
    overlap = config.CHUNK_OVERLAP if overlap is None else overlap
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            end = _natural_break(text, start, end)
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        # Step back for the overlap, then forward to the start of a word.
        next_start = max(end - overlap, start + 1)
        while next_start < end and not text[next_start - 1].isspace():
            next_start += 1
        start = next_start
    return [c for c in chunks if c]


def _natural_break(text: str, start: int, end: int) -> int:
    """Prefer to cut at a paragraph, then a line, then a sentence, then a word."""
    earliest = start + (end - start) // 2
    for mark in ("\n\n", "\n", ". ", " "):
        position = text.rfind(mark, earliest, end)
        if position != -1:
            return position + len(mark)
    return end
