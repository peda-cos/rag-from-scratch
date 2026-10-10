"""Deterministic tokenisation and sentence splitting shared by every stage."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .corpus import Document

TOKEN_RE = re.compile(r"[a-z0-9_]+")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_STRIP = " \t-*\u2022"

STOPWORDS = frozenset(
    """
    what when where which who why how is are was were be been the a an of for
    to in on at by with and or not it its this that from as if than then
    there their will would can could should have has had into after before
    over under per do does did only also
    """.split()
)


def tokenize(text: str) -> tuple[str, ...]:
    """Lowercase content tokens; underscores keep identifiers intact."""
    return tuple(
        token
        for token in TOKEN_RE.findall(text.lower())
        if token not in STOPWORDS and len(token) > 1
    )


def sentences(text: str) -> tuple[str, ...]:
    """Split sentence-shaped text on punctuation or newlines."""
    parts = (part.strip(_STRIP) for part in _SENTENCE_RE.split(text.strip()))
    return tuple(part for part in parts if part)


def document_text(doc: Document) -> str:
    """Full retrievable document text, including title, symbol, and body."""
    if doc.symbol:
        return f"{doc.title} ({doc.symbol}). {doc.body}"
    return f"{doc.title}. {doc.body}"


def document_body_chunks(body: str, size: int) -> tuple[str, ...]:
    """Fixed non-overlapping whitespace-token windows over a document body."""
    if size < 1:
        raise ValueError("chunk size must be at least 1")
    tokens = body.split()
    if not tokens:
        raise ValueError("document body must not be empty")
    return tuple(
        " ".join(tokens[start : start + size])
        for start in range(0, len(tokens), size)
    )
