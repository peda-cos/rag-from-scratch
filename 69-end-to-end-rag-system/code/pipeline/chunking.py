"""Recursive, sentence, and fixed-window chunkers with stable source anchors."""

from __future__ import annotations

from collections.abc import Sequence

from .text import sentences
from .types import Chunk, Document

DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", "? ", "! ", " ")
DEFAULT_TARGET = 260
STRATEGIES = frozenset({"recursive", "sentence", "fixed"})


def _trim_span(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _hard_split_span(
    text: str, start: int, end: int, size: int
) -> list[tuple[int, int]]:
    """Split one oversized span at word boundaries, never exceeding ``size``."""
    spans: list[tuple[int, int]] = []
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
        trimmed = _trim_span(text, cursor, cut)
        if trimmed[0] < trimmed[1]:
            spans.append(trimmed)
        cursor = cut
        while cursor < end and text[cursor].isspace():
            cursor += 1
    tail = _trim_span(text, cursor, end)
    if tail[0] < tail[1]:
        spans.append(tail)
    return spans


def _split_on_separator(
    text: str, start: int, end: int, separator: str
) -> list[tuple[int, int]]:
    """Split a span after each separator, keeping the separator in the piece."""
    pieces: list[tuple[int, int]] = []
    cursor = start
    while cursor < end:
        found = text.find(separator, cursor, end)
        if found < 0:
            pieces.append((cursor, end))
            break
        piece_end = found + len(separator)
        pieces.append((cursor, piece_end))
        cursor = piece_end
    return pieces


def _group_spans(
    spans: Sequence[tuple[int, int]], target: int
) -> list[tuple[int, int]]:
    """Greedily group adjacent spans up to ``target`` characters."""
    groups: list[tuple[int, int]] = []
    group_start: int | None = None
    group_end = 0
    for start, end in spans:
        if start >= end:
            continue
        if group_start is None:
            group_start, group_end = start, end
            continue
        if end - group_start <= target:
            group_end = end
        else:
            groups.append((group_start, group_end))
            group_start, group_end = start, end
    if group_start is not None:
        groups.append((group_start, group_end))
    return groups


def _recursive_spans(
    text: str,
    start: int,
    end: int,
    separators: Sequence[str],
    target: int,
) -> list[tuple[int, int]]:
    start, end = _trim_span(text, start, end)
    if start >= end:
        return []
    if end - start <= target:
        return [(start, end)]
    for index, separator in enumerate(separators):
        if separator == "":
            return _hard_split_span(text, start, end, target)
        pieces = _split_on_separator(text, start, end, separator)
        if len(pieces) < 2:
            continue
        result: list[tuple[int, int]] = []
        for group_start, group_end in _group_spans(pieces, target):
            if group_end - group_start <= target:
                trimmed = _trim_span(text, group_start, group_end)
                if trimmed[0] < trimmed[1]:
                    result.append(trimmed)
            else:
                result.extend(
                    _recursive_spans(
                        text,
                        group_start,
                        group_end,
                        separators[index + 1 :],
                        target,
                    )
                )
        if result:
            return result
    return _hard_split_span(text, start, end, target)


def _sentence_spans(text: str, target: int) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    cursor = 0
    pending: list[str] = []
    pending_length = 0

    def flush() -> None:
        nonlocal cursor, pending, pending_length
        if not pending:
            return
        for sentence in pending:
            found = text.find(sentence, cursor)
            if found < 0:
                raise ValueError("sentence split lost its source offset")
            sentence_start = found
            sentence_end = found + len(sentence)
            spans.append((sentence_start, sentence_end))
            cursor = sentence_end
        pending = []
        pending_length = 0

    for sentence in sentences(text):
        if len(sentence) > target:
            flush()
            found = text.find(sentence, cursor)
            if found < 0:
                raise ValueError("sentence split lost its source offset")
            spans.extend(
                _hard_split_span(text, found, found + len(sentence), target)
            )
            cursor = found + len(sentence)
            continue
        if pending and pending_length + len(sentence) > target:
            flush()
        pending.append(sentence)
        pending_length += len(sentence)
    flush()
    return spans


def _fixed_spans(text: str, target: int, overlap: int) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    if not text:
        return spans
    step = target - overlap
    start = 0
    while start < len(text):
        end = min(start + target, len(text))
        trimmed = _trim_span(text, start, end)
        if trimmed[0] < trimmed[1]:
            spans.append(trimmed)
        if end == len(text):
            break
        start += step
    return spans


class Chunker:
    """A strategy plus a locked configuration that qrels can pin."""

    def __init__(
        self,
        strategy: str = "recursive",
        target_chars: int = DEFAULT_TARGET,
        overlap: int = 0,
        separators: tuple[str, ...] = DEFAULT_SEPARATORS,
    ) -> None:
        if strategy not in STRATEGIES:
            raise ValueError(f"unknown chunker strategy: {strategy!r}")
        if not isinstance(target_chars, int) or isinstance(target_chars, bool):
            raise ValueError("target_chars must be an integer")
        if target_chars < 1:
            raise ValueError("target_chars must be at least 1")
        if not isinstance(overlap, int) or isinstance(overlap, bool):
            raise ValueError("overlap must be an integer")
        if overlap < 0:
            raise ValueError("overlap must be non-negative")
        if not separators or any(not isinstance(item, str) for item in separators):
            raise ValueError("separators must be a non-empty sequence of strings")
        if strategy == "recursive" and overlap != 0:
            raise ValueError("recursive chunking does not support overlap")
        if strategy == "sentence" and overlap != 0:
            raise ValueError("sentence chunking does not support overlap")
        if strategy == "fixed" and overlap >= target_chars:
            raise ValueError("overlap must be smaller than target_chars")
        self.strategy = strategy
        self.target_chars = target_chars
        self.overlap = overlap
        self.separators = tuple(separators)

    @property
    def lock(self) -> dict[str, object]:
        return {
            "strategy": self.strategy,
            "target_chars": self.target_chars,
            "overlap": self.overlap,
            "separators": list(self.separators),
        }

    def _spans(self, text: str) -> list[tuple[int, int]]:
        if self.strategy == "recursive":
            return _recursive_spans(
                text, 0, len(text), self.separators, self.target_chars
            )
        if self.strategy == "sentence":
            return _sentence_spans(text, self.target_chars)
        return _fixed_spans(text, self.target_chars, self.overlap)

    def chunk_document(self, document: Document) -> tuple[Chunk, ...]:
        chunks: list[Chunk] = []
        for start, end in self._spans(document.text):
            body = document.text[start:end]
            if not body:
                continue
            chunks.append(
                Chunk(
                    doc_id=document.doc_id,
                    chunk_index=len(chunks),
                    text=body,
                    start=start,
                    end=end,
                    title=document.title,
                    symbol=document.symbol,
                    strategy=self.strategy,
                )
            )
        return tuple(chunks)

    def chunk_documents(self, documents: Sequence[Document]) -> tuple[Chunk, ...]:
        seen: set[str] = set()
        chunks: list[Chunk] = []
        for document in documents:
            if document.doc_id in seen:
                raise ValueError(f"duplicate document id: {document.doc_id!r}")
            seen.add(document.doc_id)
            chunks.extend(self.chunk_document(document))
        return tuple(chunks)
