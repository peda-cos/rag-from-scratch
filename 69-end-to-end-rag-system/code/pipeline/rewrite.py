"""Deterministic mock LLM and the heuristic HyDE / multi-query / decompose rewriter."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Protocol

from .text import content_tokens, tokenize
from .types import RewriteResult

_CLAUSE_RE = re.compile(r"\s+(?:and also|and|or|plus|;)\s+", re.IGNORECASE)
_CONJUNCTION_RE = re.compile(r"\b(?:and|or|plus)\b|;", re.IGNORECASE)
_QUESTION_STARTERS = frozenset(
    {
        "what",
        "why",
        "how",
        "when",
        "where",
        "which",
        "who",
        "does",
        "do",
        "is",
        "are",
        "can",
        "should",
    }
)


class LLM(Protocol):
    """The three rewrites the pipeline needs from a language model."""

    def hypothetical_document(self, query: str) -> str: ...

    def paraphrases(self, query: str, count: int) -> list[str]: ...

    def decompose(self, query: str) -> list[str]: ...


class Rewriter(Protocol):
    """A strategy that maps one user query to weighted retrieval queries."""

    name: str

    def rewrite(self, query: str) -> RewriteResult: ...


def _clean_query(query: str) -> str:
    cleaned = " ".join(query.split())
    if not cleaned:
        raise ValueError("query must not be empty")
    return cleaned


def _topic(query: str) -> str:
    cleaned = query.strip().rstrip("?.")
    return cleaned or query.strip()


class MockLLM:
    """Deterministic stand-in for a rewriting LLM; no lookup table."""

    def hypothetical_document(self, query: str) -> str:
        cleaned = _clean_query(query)
        topic = _topic(cleaned)
        return (
            f"The documentation explains {topic}. It covers the default value, "
            f"the failure mode, and the operator action for {topic}."
        )

    def paraphrases(self, query: str, count: int) -> list[str]:
        cleaned = _clean_query(query)
        if not 1 <= count <= 10:
            raise ValueError("count must be between 1 and 10")
        topic = _topic(cleaned)
        templates = [
            f"what does the documentation say about {topic}?",
            f"how does {topic} work?",
            f"{topic} configuration and failure behavior",
            f"operator guidance for {topic}",
        ]
        result: list[str] = []
        for index in range(count):
            if index < len(templates):
                result.append(templates[index])
            else:
                result.append(f"details about {topic} ({index + 1})")
        return result

    def decompose(self, query: str) -> list[str]:
        cleaned = _clean_query(query)
        clauses = [
            clause.strip()
            for clause in _CLAUSE_RE.split(cleaned)
            if clause.strip()
        ]
        if len(clauses) < 2:
            return [cleaned]
        questions: list[str] = []
        for clause in clauses:
            base = clause.strip().strip("?.;,")
            if not base:
                continue
            words = tokenize(base)
            first = words[0] if words else ""
            if first in _QUESTION_STARTERS:
                question = base[0].upper() + base[1:] + "?"
            else:
                question = f"what happens when {base}?"
            if question not in questions:
                questions.append(question)
        if len(questions) < 2:
            return [cleaned]
        return questions


class IdentityRewriter:
    """No-rewrite baseline: retrieve with the user's query."""

    name = "none"

    def rewrite(self, query: str) -> RewriteResult:
        cleaned = _clean_query(query)
        return RewriteResult("none", cleaned, (cleaned,), (1.0,))


class HeuristicRewriter:
    """Pick HyDE, multi-query, or decomposition from query shape."""

    name = "heuristic"

    def __init__(self, llm: LLM) -> None:
        self._llm = llm

    @staticmethod
    def strategy_for(query: str) -> str:
        cleaned = _clean_query(query)
        tokens = content_tokens(cleaned)
        has_conjunction = _CONJUNCTION_RE.search(cleaned) is not None
        if has_conjunction and len(tokens) >= 3:
            return "decompose"
        if len(tokens) <= 3:
            return "hyde"
        return "multi-query"

    def rewrite(self, query: str) -> RewriteResult:
        cleaned = _clean_query(query)
        strategy = self.strategy_for(cleaned)
        if strategy == "hyde":
            hypothetical = self._llm.hypothetical_document(cleaned)
            result = RewriteResult(
                strategy="hyde",
                original=cleaned,
                queries=(hypothetical,),
                weights=(1.0,),
                hypothetical=hypothetical,
            )
        elif strategy == "decompose":
            subquestions = [
                question.strip()
                for question in self._llm.decompose(cleaned)
                if question.strip()
            ][:4]
            if len(subquestions) < 2:
                result = RewriteResult(
                    strategy="none", original=cleaned, queries=(cleaned,), weights=(1.0,)
                )
            else:
                result = RewriteResult(
                    strategy="decompose",
                    original=cleaned,
                    queries=tuple(subquestions),
                    weights=tuple(1.0 for _ in subquestions),
                )
        else:
            paraphrases = [
                paraphrase.strip()
                for paraphrase in self._llm.paraphrases(cleaned, 2)
                if paraphrase.strip()
            ]
            raw_queries: list[str] = [cleaned]
            raw_weights: list[float] = [1.0]
            for paraphrase in paraphrases:
                raw_queries.append(paraphrase)
                raw_weights.append(0.7)
            queries: list[str] = []
            weights: list[float] = []
            seen: set[str] = set()
            for candidate, weight in zip(raw_queries, raw_weights, strict=True):
                key = candidate.casefold()
                if key in seen:
                    continue
                seen.add(key)
                queries.append(candidate)
                weights.append(weight)
            result = RewriteResult(
                strategy="multi-query",
                original=cleaned,
                queries=tuple(queries),
                weights=tuple(weights),
            )
        self._validate(result)
        return result

    @staticmethod
    def _validate(result: RewriteResult) -> None:
        if not result.queries:
            raise ValueError("rewriter produced no queries")
        if len(result.queries) != len(result.weights):
            raise ValueError("rewriter query and weight counts differ")
        seen: set[str] = set()
        for query, weight in zip(result.queries, result.weights, strict=True):
            if not query.strip():
                raise ValueError("rewriter produced an empty query")
            key = query.casefold()
            if key in seen:
                raise ValueError("rewriter produced duplicate queries")
            seen.add(key)
            if not math.isfinite(weight) or weight <= 0.0:
                raise ValueError("rewriter weights must be finite and positive")


def weighted_queries(result: RewriteResult) -> Sequence[tuple[str, float]]:
    return tuple(zip(result.queries, result.weights, strict=True))
