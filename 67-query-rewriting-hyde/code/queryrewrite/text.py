"""Deterministic text normalization shared by retrieval and guards."""

from __future__ import annotations

import re
from collections.abc import Sequence
from itertools import combinations

IDENT_RE = re.compile(r"[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*")
CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")

STOPWORDS = frozenset(
    """
    a an the and or but if then than that this these those of to in on for
    with without by as at from into over under is are was were be been being
    it its their our your we you they he she them his her not no can could
    should would may might will just very more most less least about across
    after before during out up down off again further once here there when
    where why how all any both each few other some such only own same so too
    also i
    """.split()
)


def split_parts(token: str) -> list[str]:
    """Split camelCase, snake_case, dot, and dash runs into lowercase parts."""
    spaced = CAMEL_BOUNDARY.sub(" ", token)
    return [part.lower() for part in re.split(r"[^A-Za-z0-9]+", spaced) if part]


def stem(token: str) -> str:
    """Small deterministic suffix stemmer for the fixture's English vocabulary."""
    lowered = token.lower()
    if len(lowered) <= 3:
        return lowered
    if lowered.endswith("ies") and len(lowered) > 4:
        return lowered[:-3] + "y"
    for suffix in ("ing", "ed"):
        if lowered.endswith(suffix) and len(lowered) - len(suffix) >= 4:
            return lowered[: -len(suffix)]
    if lowered.endswith("es") and len(lowered) > 4:
        return lowered[:-2]
    if lowered.endswith("s") and not lowered.endswith("ss"):
        return lowered[:-1]
    return lowered


def tokenize(text: str) -> list[str]:
    """BM25 tokenizer: exact compound token plus stemmed subword parts."""
    tokens: list[str] = []
    for match in IDENT_RE.findall(text):
        whole = match.lower()
        tokens.append(whole)
        for part in split_parts(match):
            normalized = stem(part)
            if normalized != whole:
                tokens.append(normalized)
    return tokens


def embedding_tokenize(text: str) -> list[str]:
    """Subword-only tokenizer used by the hash embedder and Jaccard guards."""
    tokens: list[str] = []
    for match in IDENT_RE.findall(text):
        for part in split_parts(match):
            normalized = stem(part)
            if normalized not in STOPWORDS:
                tokens.append(normalized)
    return tokens


def content_words(text: str) -> list[str]:
    """Readable lowercase content words, deduped in first-seen order."""
    seen: set[str] = set()
    words: list[str] = []
    for match in IDENT_RE.findall(text):
        for part in split_parts(match):
            if part in STOPWORDS or part in seen:
                continue
            seen.add(part)
            words.append(part)
    return words


def jaccard(left: str, right: str) -> float:
    """Token-set Jaccard; identical tokenless strings are a perfect match."""
    left_tokens = set(embedding_tokenize(left))
    right_tokens = set(embedding_tokenize(right))
    union = left_tokens | right_tokens
    if not union:
        return 1.0 if left.strip().lower() == right.strip().lower() else 0.0
    return len(left_tokens & right_tokens) / len(union)


def mean_pairwise_jaccard(items: Sequence[str]) -> float:
    """Mean Jaccard over every unordered pair; zero for fewer than two items."""
    if len(items) < 2:
        return 0.0
    scores = [jaccard(left, right) for left, right in combinations(items, 2)]
    return sum(scores) / len(scores)


def cap_sentences(text: str, max_sentences: int, max_chars: int) -> str:
    """Keep whole leading sentences, then hard-cap the character count."""
    if max_sentences < 1:
        raise ValueError("max_sentences must be at least 1")
    if max_chars < 1:
        raise ValueError("max_chars must be at least 1")
    cleaned = " ".join(text.split())
    if not cleaned:
        return ""
    sentences = SENTENCE_RE.split(cleaned)
    capped = " ".join(sentences[:max_sentences]).strip()
    if len(capped) <= max_chars:
        return capped
    cut = capped[:max_chars]
    boundary = cut.rfind(" ")
    if boundary > 0:
        cut = cut[:boundary]
    trimmed = cut.rstrip(" \t,;:-")
    return trimmed if trimmed else capped[:max_chars]
