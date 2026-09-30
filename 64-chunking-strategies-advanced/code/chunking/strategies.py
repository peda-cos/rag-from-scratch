"""Five chunking strategies with exact source offsets."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import replace

from .embedding import Embedder, cosine, mock_embed
from .types import Chunk

DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", "? ", "! ", " ", "")

_PARAGRAPH_RE = re.compile(r"\n[ \t]*\n+")
_HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*$", re.MULTILINE)
_CLOSERS = "\"')]}\u201d\u2019"
_ABBREVIATIONS = frozenset(
    """
    approx co dr e.g etc fig i.e inc jan feb mar apr jun jul aug sep sept oct
    nov dec jr ltd mr mrs ms mt no nos prof sr st u.k u.s vs
    """.split()
)


def _trim_span(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _hard_split_span(
    text: str, start: int, end: int, size: int
) -> list[tuple[int, int]]:
    """Split one oversized span into <= size pieces, preferring word boundaries."""
    if size <= 0:
        raise ValueError("size must be positive")
    pieces: list[tuple[int, int]] = []
    cursor = start
    while end - cursor > size:
        limit = cursor + size
        floor = cursor + max(1, size // 2)
        cut = limit
        for candidate in range(limit, floor - 1, -1):
            if text[candidate - 1].isspace():
                cut = candidate - 1
                break
        if cut <= cursor:
            cut = limit
        piece = _trim_span(text, cursor, cut)
        if piece[0] < piece[1]:
            pieces.append(piece)
        cursor = cut
        while cursor < end and text[cursor].isspace():
            cursor += 1
    tail = _trim_span(text, cursor, end)
    if tail[0] < tail[1]:
        pieces.append(tail)
    return pieces


def fixed_window(text: str, size: int, overlap: int) -> list[Chunk]:
    """Cut every ``size`` characters, repeating ``overlap`` characters."""
    if size <= 0:
        raise ValueError("size must be positive")
    if overlap < 0 or overlap >= size:
        raise ValueError("overlap must satisfy 0 <= overlap < size")
    if not text:
        return []
    chunks: list[Chunk] = []
    start = 0
    step = size - overlap
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append(
            Chunk(
                text=text[start:end],
                start=start,
                end=end,
                strategy="fixed_window",
            )
        )
        if end == len(text):
            break
        start += step
    return chunks


def _is_abbreviation(text: str, start: int, punctuation: int) -> bool:
    cursor = punctuation - 1
    while cursor >= start and (
        text[cursor].isalnum() or text[cursor] in ".'\u2019-"
    ):
        cursor -= 1
    word = text[cursor + 1 : punctuation].lower()
    if word in _ABBREVIATIONS:
        return True
    # A single initial ("J. Smith") is not a sentence boundary.
    return len(word) == 1 and word.isalpha()


def _sentences_in_paragraph(
    text: str, start: int, end: int
) -> list[tuple[int, int]]:
    start, end = _trim_span(text, start, end)
    if start >= end:
        return []
    if text[start:end].lstrip().startswith("#"):
        return [(start, end)]
    sentences: list[tuple[int, int]] = []
    position = start
    while position < end:
        while position < end and text[position].isspace():
            position += 1
        if position >= end:
            break
        sentence_start = position
        boundary: int | None = None
        index = position
        while index < end:
            character = text[index]
            if character in ".!?":
                after = index + 1
                while after < end and text[after] in _CLOSERS:
                    after += 1
                if after == end or text[after].isspace():
                    if not _is_abbreviation(text, sentence_start, index):
                        boundary = after
                        break
            index += 1
        if boundary is None:
            boundary = end
        trimmed = _trim_span(text, sentence_start, boundary)
        if trimmed[0] < trimmed[1]:
            sentences.append(trimmed)
        position = boundary
        if position <= sentence_start:
            position = sentence_start + 1
    return sentences


def split_sentences(text: str) -> list[tuple[int, int]]:
    """Return sentence spans, treating blank-line paragraphs as hard boundaries."""
    spans: list[tuple[int, int]] = []
    cursor = 0
    for match in _PARAGRAPH_RE.finditer(text):
        spans.extend(_sentences_in_paragraph(text, cursor, match.start()))
        cursor = match.end()
    spans.extend(_sentences_in_paragraph(text, cursor, len(text)))
    return spans


def sentence_chunks(text: str, target: int) -> list[Chunk]:
    """Pack whole sentences up to ``target`` characters."""
    if target <= 0:
        raise ValueError("target must be positive")
    spans = split_sentences(text)
    if not spans:
        return []
    chunks: list[Chunk] = []
    group_start: int | None = None
    group_end = 0

    def flush() -> None:
        nonlocal group_start, group_end
        if group_start is not None:
            chunks.append(
                Chunk(
                    text=text[group_start:group_end],
                    start=group_start,
                    end=group_end,
                    strategy="sentence",
                )
            )
        group_start = None
        group_end = 0

    for start, end in spans:
        if end - start > target:
            flush()
            for piece_start, piece_end in _hard_split_span(text, start, end, target):
                chunks.append(
                    Chunk(
                        text=text[piece_start:piece_end],
                        start=piece_start,
                        end=piece_end,
                        strategy="sentence",
                    )
                )
            continue
        if group_start is None:
            group_start, group_end = start, end
        elif end - group_start <= target:
            group_end = end
        else:
            flush()
            group_start, group_end = start, end
    flush()
    return chunks


def recursive_split(
    text: str, separators: Sequence[str], target: int
) -> list[Chunk]:
    """Prefer the strongest separator, recurse into pieces that still overflow."""
    if target <= 0:
        raise ValueError("target must be positive")

    def split_range(
        start: int, end: int, separator_index: int
    ) -> list[tuple[int, int]]:
        if start >= end:
            return []
        if end - start <= target:
            return [(start, end)]
        for index in range(separator_index, len(separators)):
            separator = separators[index]
            if separator == "":
                return _hard_split_span(text, start, end, target)
            first = text.find(separator, start, end)
            if first == -1:
                continue
            pieces: list[tuple[int, int]] = []
            cursor = start
            while cursor < end:
                found = text.find(separator, cursor, end)
                if found == -1:
                    pieces.append((cursor, end))
                    break
                piece_end = found + len(separator)
                pieces.append((cursor, piece_end))
                cursor = piece_end
            grouped: list[tuple[int, int]] = []
            group_start: int | None = None
            group_end = 0
            for piece_start, piece_end in pieces:
                if piece_end - piece_start > target:
                    if group_start is not None:
                        grouped.append((group_start, group_end))
                        group_start = None
                    grouped.extend(split_range(piece_start, piece_end, index + 1))
                    continue
                if group_start is None:
                    group_start, group_end = piece_start, piece_end
                elif piece_end - group_start <= target:
                    group_end = piece_end
                else:
                    grouped.append((group_start, group_end))
                    group_start, group_end = piece_start, piece_end
            if group_start is not None:
                grouped.append((group_start, group_end))
            return grouped
        return _hard_split_span(text, start, end, target)

    return [
        Chunk(
            text=text[start:end],
            start=start,
            end=end,
            strategy="recursive_split",
        )
        for start, end in split_range(0, len(text), 0)
        if text[start:end].strip()
    ]


def semantic_chunks(
    text: str,
    similarity_threshold: float,
    *,
    max_chars: int = 800,
    embed: Embedder = mock_embed,
) -> list[Chunk]:
    """Group sentences while cosine to the running centroid stays high enough."""
    if not -1.0 <= similarity_threshold <= 1.0:
        raise ValueError("similarity_threshold must be within [-1, 1]")
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    spans = split_sentences(text)
    if not spans:
        return []
    chunks: list[Chunk] = []
    group_start: int | None = None
    group_end = 0
    vector_sum: list[float] | None = None
    count = 0

    def flush() -> None:
        nonlocal group_start, group_end, vector_sum, count
        if group_start is not None:
            chunks.append(
                Chunk(
                    text=text[group_start:group_end],
                    start=group_start,
                    end=group_end,
                    strategy="semantic",
                )
            )
        group_start = None
        group_end = 0
        vector_sum = None
        count = 0

    def begin(sentence_start: int, sentence_end: int) -> None:
        nonlocal group_start, group_end, vector_sum, count
        vector = embed(text[sentence_start:sentence_end])
        group_start, group_end = sentence_start, sentence_end
        vector_sum = list(vector)
        count = 1

    for start, end in spans:
        if end - start > max_chars:
            flush()
            for piece_start, piece_end in _hard_split_span(
                text, start, end, max_chars
            ):
                chunks.append(
                    Chunk(
                        text=text[piece_start:piece_end],
                        start=piece_start,
                        end=piece_end,
                        strategy="semantic",
                    )
                )
            continue
        if group_start is None:
            begin(start, end)
            continue
        assert vector_sum is not None
        centroid = [value / count for value in vector_sum]
        similarity = cosine(embed(text[start:end]), centroid)
        if end - group_start > max_chars or similarity < similarity_threshold:
            flush()
            begin(start, end)
            continue
        vector_sum = [
            current + added
            for current, added in zip(
                vector_sum, embed(text[start:end]), strict=True
            )
        ]
        group_end = end
        count += 1
    flush()
    return chunks


def _section_chunks(
    text: str,
    start: int,
    end: int,
    context: str,
    target: int,
) -> list[Chunk]:
    start, end = _trim_span(text, start, end)
    if start >= end:
        return []
    section = text[start:end]
    if len(section) <= target:
        return [
            Chunk(
                text=section,
                start=start,
                end=end,
                strategy="structural_markdown",
                context=context,
            )
        ]
    return [
        Chunk(
            text=section[piece.start : piece.end],
            start=start + piece.start,
            end=start + piece.end,
            strategy="structural_markdown",
            context=context,
        )
        for piece in recursive_split(section, DEFAULT_SEPARATORS, target)
    ]


def structural_markdown(text: str, *, target: int = 800) -> list[Chunk]:
    """Cut at ATX headings, carrying the parent heading path as context."""
    if target <= 0:
        raise ValueError("target must be positive")
    matches = list(_HEADING_RE.finditer(text))
    if not matches:
        return [
            replace(chunk, strategy="structural_markdown")
            for chunk in recursive_split(text, DEFAULT_SEPARATORS, target)
        ]

    chunks: list[Chunk] = []
    preamble_end = matches[0].start()
    chunks.extend(_section_chunks(text, 0, preamble_end, "", target))

    stack: list[tuple[int, str]] = []
    for index, match in enumerate(matches):
        level = len(match.group(1))
        title = match.group(2).strip()
        section_start = match.start()
        section_end = (
            matches[index + 1].start() if index + 1 < len(matches) else len(text)
        )
        while stack and stack[-1][0] >= level:
            stack.pop()
        context = " > ".join(stack_title for _, stack_title in stack)
        stack.append((level, title))
        body = text[match.end() : section_end]
        if not body.strip():
            continue
        chunks.extend(
            _section_chunks(text, section_start, section_end, context, target)
        )
    return chunks
