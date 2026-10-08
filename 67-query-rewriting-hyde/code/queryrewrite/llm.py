"""Deterministic offline stand-in for a rewriting LLM, plus the LLM contract."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

from .text import content_words, stem

CLAUSE_SPLIT_RE = re.compile(r"\s+(?:and also|and|plus)\s+|;", re.IGNORECASE)
QUESTION_STARTERS = frozenset(
    {"what", "why", "how", "when", "where", "which", "who", "does", "do", "is",
     "are", "can", "should", "will"}
)

SYNONYMS: dict[str, str] = {
    "fail": "abort",
    "fails": "aborted",
    "failed": "aborted",
    "failing": "aborting",
    "failure": "abort",
    "upload": "multipart upload",
    "uploads": "multipart uploads",
    "budget": "retry budget",
    "gone": "exhausted",
    "exhausted": "exhausted",
    "cancel": "abort",
    "cancelled": "aborted",
    "canceled": "aborted",
    "remove": "delete",
    "removes": "deletes",
    "delete": "delete",
    "old": "aged",
    "aged": "aged",
    "cleanup": "lifecycle expiration",
    "files": "objects",
    "file": "object",
    "replica": "bucket replica",
    "replicas": "bucket replicas",
    "encrypt": "SSE-KMS encryption",
    "encrypted": "SSE-KMS encrypted",
    "encryption": "SSE-KMS encryption",
    "key": "customer-managed key",
    "keys": "customer-managed keys",
    "kept": "retained",
    "long": "retention",
    "audit": "audit event",
    "presign": "presigned URL",
    "presigned": "presigned URL",
}


class LLM(Protocol):
    """The three rewrites the pipeline needs from a language model."""

    def hypothetical_document(self, query: str) -> str: ...

    def paraphrases(self, query: str, count: int) -> list[str]: ...

    def decompose(self, query: str) -> list[str]: ...


@dataclass(frozen=True, slots=True)
class MockEntry:
    hypothetical: str
    paraphrases: tuple[str, ...]
    subquestions: tuple[str, ...]


def _clean_query(query: str) -> str:
    cleaned = query.strip()
    if not cleaned:
        raise ValueError("query must not be empty")
    return cleaned


def _expanded(query: str) -> str:
    words = content_words(query)
    expanded: list[str] = []
    for word in words:
        replacement = SYNONYMS.get(word) or SYNONYMS.get(stem(word))
        expanded.append(replacement if replacement is not None else word)
    joined = " ".join(expanded).strip()
    if joined:
        return joined
    fallback = " ".join(query.split()).lower()
    return fallback or "this topic"


def _fallback_paraphrases(query: str, count: int) -> list[str]:
    expanded = _expanded(query)
    templates = [
        f"what is {expanded}?",
        f"how does {expanded} work?",
        f"tell me about {expanded}.",
        f"what should an operator know about {expanded}?",
        f"details for {expanded}",
    ]
    result: list[str] = []
    for index in range(count):
        if index < len(templates):
            result.append(templates[index])
        else:
            result.append(f"details for {expanded} ({index + 1})")
    return result


def _as_question(clause: str) -> str:
    base = clause.strip().strip("?.;,")
    if not base:
        return base
    first = next(iter(content_words(base)), "")
    if first in QUESTION_STARTERS:
        return base[0].upper() + base[1:] + "?"
    return "what happens when " + base + "?"


def _fallback_decomposition(query: str) -> list[str]:
    clauses = [clause.strip() for clause in CLAUSE_SPLIT_RE.split(query) if clause.strip()]
    if len(clauses) < 2:
        return [query]
    if any(len(content_words(clause)) < 2 for clause in clauses):
        return [query]
    unique: list[str] = []
    for clause in clauses:
        question = _as_question(clause)
        if question and question not in unique:
            unique.append(question)
    if len(unique) < 2:
        return [query]
    return unique


class MockLLM:
    """Lookup-backed deterministic LLM with a synonym-expansion fallback."""

    def __init__(self, entries: Mapping[str, MockEntry]) -> None:
        if not entries:
            raise ValueError("at least one mock entry is required")
        copied: dict[str, MockEntry] = {}
        for query, entry in entries.items():
            cleaned = _clean_query(query)
            if not entry.hypothetical.strip():
                raise ValueError("mock hypothetical must not be empty")
            if not entry.paraphrases or any(
                not paraphrase.strip() for paraphrase in entry.paraphrases
            ):
                raise ValueError("mock paraphrases must be non-empty")
            if not entry.subquestions or any(
                not question.strip() for question in entry.subquestions
            ):
                raise ValueError("mock subquestions must be non-empty")
            copied[cleaned] = entry
        self._entries = copied

    def hypothetical_document(self, query: str) -> str:
        cleaned = _clean_query(query)
        entry = self._entries.get(cleaned)
        if entry is not None:
            return entry.hypothetical.strip()
        return (
            f"The documentation covers {_expanded(cleaned)}. "
            "It describes the request, the failure conditions, and the operator "
            "action for this topic."
        )

    def paraphrases(self, query: str, count: int) -> list[str]:
        cleaned = _clean_query(query)
        if not 1 <= count <= 10:
            raise ValueError("count must be between 1 and 10")
        entry = self._entries.get(cleaned)
        items = (
            [paraphrase.strip() for paraphrase in entry.paraphrases if paraphrase.strip()]
            if entry is not None
            else []
        )
        if len(items) < count:
            for candidate in _fallback_paraphrases(cleaned, count):
                if candidate not in items:
                    items.append(candidate)
                if len(items) >= count:
                    break
        index = len(items)
        while len(items) < count:
            items.append(f"details for {_expanded(cleaned)} ({index + 1})")
            index += 1
        return items[:count]

    def decompose(self, query: str) -> list[str]:
        cleaned = _clean_query(query)
        entry = self._entries.get(cleaned)
        if entry is not None:
            return [question.strip() for question in entry.subquestions]
        return _fallback_decomposition(cleaned)
