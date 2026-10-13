"""Deterministic tokenization, sentence splitting, overlap, and claim helpers."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[._/-][A-Za-z0-9]+)*")
_PART_RE = re.compile(r"[._/-]+")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_CITATION_RE = re.compile(r"\s*\[[^\]\s]+:[0-9]+\]")
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")

STOPWORDS = frozenset(
    """
    a an and are as at be been before by can could do does did for from has
    have how i if in into is it its may might must no not of on or our should
    so than that the their them then there these they this to was we were what
    when where which who why will with would you your
    """.split()
)

REFUSAL = "I do not know"


def tokenize(text: str) -> list[str]:
    """Lowercase tokens; identifiers stay whole and are also split into parts.

    ``CACHE_TOKEN_TTL`` therefore matches the whole symbol and ``cache``,
    ``token``, ``ttl`` independently. The duplication is intentional for the
    small lexical indexes in this module.
    """
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text):
        lowered = raw.lower()
        tokens.append(lowered)
        if _PART_RE.search(lowered) is not None:
            tokens.extend(part for part in _PART_RE.split(lowered) if part)
    return tokens


def stem(token: str) -> str:
    """Small deterministic suffix stemmer for this fixture's English text."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 5 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 5 and token.endswith("ion"):
        return token[:-3]
    if len(token) > 4 and token.endswith("ed"):
        return token[:-2]
    if len(token) > 4 and token.endswith("es"):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    if len(token) > 4 and token.endswith("e"):
        return token[:-1]
    return token


def content_tokens(text: str) -> list[str]:
    """Stopword-free, stemmed tokens used by coverage, metrics, and features."""
    return [stem(token) for token in tokenize(text) if token not in STOPWORDS]


def unique_content(text: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(content_tokens(text)))


def coverage(query: str, text: str) -> float:
    """Fraction of unique query content tokens present in ``text``."""
    wanted = unique_content(query)
    if not wanted:
        return 0.0
    present = set(content_tokens(text))
    return sum(1 for token in wanted if token in present) / len(wanted)


def jaccard(left: str, right: str) -> float:
    """Content-token Jaccard similarity, used for duplicate and leak checks."""
    a = set(unique_content(left))
    b = set(unique_content(right))
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def sentences(text: str) -> tuple[str, ...]:
    """Split on sentence punctuation followed by whitespace."""
    stripped = text.strip()
    if not stripped:
        return ()
    parts = [part.strip() for part in _SENTENCE_RE.split(stripped)]
    return tuple(part for part in parts if part)


def sigmoid(value: float) -> float:
    if value >= 0.0:
        exponent = math.exp(-value)
        return 1.0 / (1.0 + exponent)
    exponent = math.exp(value)
    return exponent / (1.0 + exponent)


def strip_citations(text: str) -> str:
    return _CITATION_RE.sub("", text).strip()


def extract_claims(answer: str) -> tuple[str, ...]:
    """Claim-shaped sentences with anchors removed; refusal yields no claims."""
    cleaned = strip_citations(answer)
    if not cleaned or cleaned.casefold() == REFUSAL.casefold():
        return ()
    return sentences(cleaned)


def numbers(text: str) -> tuple[str, ...]:
    return tuple(_NUMBER_RE.findall(text))


def normalized_characters(text: str) -> str:
    return _NON_ALNUM_RE.sub(" ", text.lower()).strip()


def char_trigrams(text: str) -> set[str]:
    compact = re.sub(r"\s+", " ", normalized_characters(text))
    if len(compact) < 3:
        return set()
    return {compact[index : index + 3] for index in range(len(compact) - 2)}


def trigram_jaccard(left: str, right: str) -> float:
    a = char_trigrams(left)
    b = char_trigrams(right)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def floor3(value: float) -> float:
    return math.floor(value * 1000.0 + 1e-12) / 1000.0


def mean(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)
