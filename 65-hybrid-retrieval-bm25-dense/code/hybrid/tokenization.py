"""Deterministic tokenizers for lexical and hash-embedding retrieval."""

from __future__ import annotations

import re

IDENT_RE = re.compile(r"[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*")
CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")

# Function words add noise to a hashed bag-of-words vector; BM25 intentionally
# keeps them because smoothed IDF already drives their contribution to zero.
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
    """Split camelCase, snake_case, dot and dash runs into lowercase parts."""
    spaced = CAMEL_BOUNDARY.sub(" ", token)
    return [part.lower() for part in re.split(r"[^A-Za-z0-9]+", spaced) if part]


def tokenize(text: str) -> list[str]:
    """BM25 tokenizer: keep each compound token and add its subword parts."""
    tokens: list[str] = []
    for match in IDENT_RE.findall(text):
        tokens.append(match.lower())
        parts = split_parts(match)
        if len(parts) > 1:
            tokens.extend(parts)
    return tokens


def embedding_tokenize(text: str) -> list[str]:
    """Subword-only tokenizer used by the deterministic hash embedder."""
    tokens: list[str] = []
    for match in IDENT_RE.findall(text):
        tokens.extend(split_parts(match))
    return [token for token in tokens if token not in STOPWORDS]
