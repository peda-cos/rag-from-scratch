"""Compact trained cross-encoder over jointly-computed pair features.

This is a deliberately small stand-in for lesson 66's transformer. Every
feature depends on both the query and the chunk, the pair is scored jointly,
and no document-side vector is cached independently. The listwise training
objective is the same one used by the transformer version.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Sequence
from typing import Protocol

from .text import (
    content_tokens,
    coverage,
    sentences,
    sigmoid,
    trigram_jaccard,
    unique_content,
)
from .types import Candidate, Chunk, RankedChunk, TrainingGroup

N_FEATURES = 13
FEATURE_NAMES = (
    "full_coverage",
    "idf_coverage",
    "body_coverage",
    "title_coverage",
    "symbol_coverage",
    "bigram_coverage",
    "exact_phrase",
    "max_sentence_coverage",
    "char_trigram_jaccard",
    "proximity",
    "term_density",
    "length_fit",
    "position",
)


def _clamp(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return max(0.0, min(1.0, value))


def _contains_subsequence(haystack: Sequence[str], needle: Sequence[str]) -> bool:
    if not needle or len(needle) > len(haystack):
        return False
    for start in range(len(haystack) - len(needle) + 1):
        if all(
            haystack[start + offset] == token
            for offset, token in enumerate(needle)
        ):
            return True
    return False


def _bigram_coverage(query_tokens: Sequence[str], text_tokens: Sequence[str]) -> float:
    if len(query_tokens) < 2 or len(text_tokens) < 2:
        return 0.0
    wanted = {
        (query_tokens[index], query_tokens[index + 1])
        for index in range(len(query_tokens) - 1)
    }
    present = {
        (text_tokens[index], text_tokens[index + 1])
        for index in range(len(text_tokens) - 1)
    }
    return len(wanted & present) / len(wanted)


class FeatureExtractor:
    """The 13 pairwise features, plus corpus IDF fitted from the chunks."""

    def __init__(self, chunks: Sequence[Chunk]) -> None:
        if not chunks:
            raise ValueError("at least one chunk is required")
        self.chunks = tuple(chunks)
        document_count = len(self.chunks)
        document_frequencies: Counter[str] = Counter()
        for chunk in self.chunks:
            document_frequencies.update(set(content_tokens(chunk.index_text())))
        self._document_count = document_count
        self._idf: dict[str, float] = {
            token: math.log(
                1.0
                + (document_count - frequency + 0.5) / (frequency + 0.5)
            )
            for token, frequency in document_frequencies.items()
        }
        self._default_idf = math.log(
            1.0 + (document_count + 0.5) / 0.5
        )

    @property
    def size(self) -> int:
        return N_FEATURES

    def idf(self, token: str) -> float:
        return self._idf.get(token, self._default_idf)

    def features(self, query: str, chunk: Chunk) -> tuple[float, ...]:
        if not query.strip():
            raise ValueError("query must not be empty")
        query_unique = unique_content(query)
        if not query_unique:
            return tuple(0.0 for _ in FEATURE_NAMES)
        query_set = set(query_unique)

        full_text = chunk.index_text()
        full_tokens = content_tokens(full_text)
        body_tokens = content_tokens(chunk.text)
        title_tokens = content_tokens(chunk.title)
        symbol_tokens = (
            content_tokens(chunk.symbol) if chunk.symbol is not None else []
        )
        full_set = set(full_tokens)
        body_set = set(body_tokens)
        title_set = set(title_tokens)
        symbol_set = set(symbol_tokens)

        full_coverage = len(query_set & full_set) / len(query_set)
        body_coverage = len(query_set & body_set) / len(query_set)
        title_coverage = len(query_set & title_set) / len(query_set)
        symbol_coverage = (
            len(query_set & symbol_set) / len(query_set) if symbol_set else 0.0
        )
        denominator = sum(self.idf(token) for token in query_set)
        idf_coverage = (
            sum(self.idf(token) for token in query_set if token in full_set)
            / denominator
            if denominator > 0.0
            else 0.0
        )

        query_content = content_tokens(query)
        bigram_coverage = _bigram_coverage(query_content, full_tokens)
        exact_phrase = (
            1.0 if _contains_subsequence(full_tokens, query_content) else 0.0
        )
        sentence_scores = [coverage(query, sentence) for sentence in sentences(chunk.text)]
        max_sentence_coverage = max(sentence_scores) if sentence_scores else 0.0
        char_score = trigram_jaccard(query, full_text)

        positions = [
            (index, token)
            for index, token in enumerate(full_tokens)
            if token in query_set
        ]
        proximity = 0.0
        if len({token for _, token in positions}) >= 2:
            best = len(full_tokens) + 1
            for left in range(len(positions)):
                seen: set[str] = set()
                for right in range(left, len(positions)):
                    seen.add(positions[right][1])
                    if len(seen) >= 2:
                        span = positions[right][0] - positions[left][0] + 1
                        best = min(best, span)
                        break
            proximity = _clamp(
                1.0 - best / max(1, len(full_tokens))
            )

        query_counts = Counter(body_tokens)
        term_density = _clamp(
            sum(query_counts[token] for token in query_set)
            / max(1, len(body_tokens))
        )
        length_fit = _clamp(
            1.0
            - abs(len(body_tokens) - len(query_content))
            / max(len(body_tokens), len(query_content), 1)
        )
        first_position = positions[0][0] if positions else None
        position = 0.0 if first_position is None else 1.0 / (1.0 + first_position)

        return (
            _clamp(full_coverage),
            _clamp(idf_coverage),
            _clamp(body_coverage),
            _clamp(title_coverage),
            _clamp(symbol_coverage),
            _clamp(bigram_coverage),
            _clamp(exact_phrase),
            _clamp(max_sentence_coverage),
            _clamp(char_score),
            _clamp(proximity),
            _clamp(term_density),
            _clamp(length_fit),
            _clamp(position),
        )


FeatureSample = tuple[tuple[float, ...], float]
FeatureGroup = tuple[FeatureSample, ...]


class CrossEncoder:
    """One tanh hidden layer over pair features, trained with listwise loss."""

    def __init__(
        self,
        n_features: int = N_FEATURES,
        hidden: int = 8,
        seed: int = 69,
    ) -> None:
        if n_features < 1:
            raise ValueError("n_features must be positive")
        if hidden < 1:
            raise ValueError("hidden must be positive")
        self.n_features = n_features
        self.hidden = hidden
        generator = random.Random(seed)
        self.w1: list[list[float]] = [
            [generator.gauss(0.0, 0.2) for _ in range(hidden)]
            for _ in range(n_features)
        ]
        self.b1: list[float] = [0.0] * hidden
        self.w2: list[float] = [generator.gauss(0.0, 0.2) for _ in range(hidden)]
        self.b2 = 0.0

    def _forward(self, features: Sequence[float]) -> tuple[list[float], float]:
        if len(features) != self.n_features:
            raise ValueError(
                f"expected {self.n_features} features, got {len(features)}"
            )
        hidden: list[float] = []
        for column in range(self.hidden):
            total = self.b1[column]
            for row, value in enumerate(features):
                total += value * self.w1[row][column]
            hidden.append(math.tanh(total))
        logit = self.b2 + sum(
            hidden[column] * self.w2[column] for column in range(self.hidden)
        )
        return hidden, logit

    def predict(self, features: Sequence[float]) -> float:
        return self._forward(features)[1]

    def confidence(self, features: Sequence[float]) -> float:
        return sigmoid(self.predict(features))

    def train(
        self,
        groups: Sequence[FeatureGroup],
        *,
        epochs: int = 200,
        lr: float = 0.05,
        l2: float = 1e-4,
    ) -> list[float]:
        if not groups:
            raise ValueError("at least one training group is required")
        if epochs < 1:
            raise ValueError("epochs must be at least 1")
        if not math.isfinite(lr) or lr <= 0.0:
            raise ValueError("lr must be finite and positive")
        if not math.isfinite(l2) or l2 < 0.0:
            raise ValueError("l2 must be finite and non-negative")
        for group_index, group in enumerate(groups):
            if len(group) < 2:
                raise ValueError(
                    f"training group {group_index} needs at least two candidates"
                )
            labels = [relevance for _, relevance in group]
            if len(set(labels)) < 2:
                raise ValueError(
                    f"training group {group_index} needs distinct relevance labels"
                )
            for features, relevance in group:
                if len(features) != self.n_features:
                    raise ValueError(
                        f"training group {group_index}: expected "
                        f"{self.n_features} features, got {len(features)}"
                    )
                if not math.isfinite(relevance) or not 0.0 <= relevance <= 1.0:
                    raise ValueError(
                        f"training group {group_index}: relevance must be in [0, 1]"
                    )
                if any(not math.isfinite(value) for value in features):
                    raise ValueError(
                        f"training group {group_index}: features must be finite"
                    )

        history: list[float] = []
        for _ in range(epochs):
            grad_w1 = [[0.0] * self.hidden for _ in range(self.n_features)]
            grad_b1 = [0.0] * self.hidden
            grad_w2 = [0.0] * self.hidden
            grad_b2 = 0.0
            loss = 0.0
            total_samples = 0

            for group in groups:
                forwards = [self._forward(sample[0]) for sample in group]
                logits = [logit for _, logit in forwards]
                maximum = max(logits)
                exponentials = [math.exp(logit - maximum) for logit in logits]
                normalizer = sum(exponentials)
                probabilities = [
                    value / normalizer for value in exponentials
                ]
                total_relevance = sum(relevance for _, relevance in group)
                targets = [
                    relevance / total_relevance for _, relevance in group
                ]
                for probability, target in zip(
                    probabilities, targets, strict=True
                ):
                    loss -= target * math.log(max(probability, 1e-12))
                for index, ((hidden, _), probability) in enumerate(
                    zip(forwards, probabilities, strict=True)
                ):
                    d_logit = probability - targets[index]
                    for column in range(self.hidden):
                        grad_w2[column] += d_logit * hidden[column]
                    grad_b2 += d_logit
                    for column in range(self.hidden):
                        d_hidden = (
                            d_logit
                            * self.w2[column]
                            * (1.0 - hidden[column] * hidden[column])
                        )
                        grad_b1[column] += d_hidden
                        for row, value in enumerate(group[index][0]):
                            grad_w1[row][column] += d_hidden * value
                total_samples += len(group)

            scale = 1.0 / max(1, total_samples)
            for row in range(self.n_features):
                for column in range(self.hidden):
                    regularization = l2 * self.w1[row][column]
                    self.w1[row][column] -= lr * (
                        grad_w1[row][column] * scale + regularization
                    )
            for column in range(self.hidden):
                self.b1[column] -= lr * grad_b1[column] * scale
                self.w2[column] -= lr * (
                    grad_w2[column] * scale + l2 * self.w2[column]
                )
            self.b2 -= lr * grad_b2 * scale
            history.append(loss / max(1, len(groups)))
        return history


class Scorer(Protocol):
    """Score chunks jointly against one query; higher is more relevant."""

    def scores(
        self, query: str, chunks: Sequence[Chunk]
    ) -> list[tuple[float, float]]: ...


class CrossEncoderScorer:
    """Adapt the trained encoder to the reranker's pair-scoring protocol."""

    def __init__(self, encoder: CrossEncoder, extractor: FeatureExtractor) -> None:
        if encoder.n_features != extractor.size:
            raise ValueError("encoder and extractor feature sizes differ")
        self.encoder = encoder
        self.extractor = extractor

    def score(self, query: str, chunks: Sequence[Chunk]) -> list[float]:
        return [confidence for confidence, _ in self.scores(query, chunks)]

    def scores(
        self, query: str, chunks: Sequence[Chunk]
    ) -> list[tuple[float, float]]:
        if not query.strip():
            raise ValueError("query must not be empty")
        results: list[tuple[float, float]] = []
        for chunk in chunks:
            features = self.extractor.features(query, chunk)
            raw = self.encoder.predict(features)
            results.append((sigmoid(raw), raw))
        return results


class CrossEncoderReranker:
    """Score every candidate jointly, then keep the top-k."""

    def __init__(self, scorer: CrossEncoderScorer) -> None:
        self.scorer = scorer

    def rerank(
        self,
        query: str,
        candidates: Sequence[Candidate],
        top_k: int,
    ) -> list[RankedChunk]:
        if not query.strip():
            raise ValueError("query must not be empty")
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        seen: set[str] = set()
        for candidate in candidates:
            if candidate.chunk.anchor in seen:
                raise ValueError(
                    f"duplicate candidate anchor: {candidate.chunk.anchor!r}"
                )
            seen.add(candidate.chunk.anchor)
        if not candidates:
            return []
        scores = self.scorer.scores(query, [candidate.chunk for candidate in candidates])
        hits = [
            RankedChunk(
                chunk=candidate.chunk,
                confidence=confidence,
                raw_score=raw,
                retrieval_rank=candidate.retrieval_rank,
            )
            for candidate, (confidence, raw) in zip(
                candidates, scores, strict=True
            )
        ]
        hits.sort(key=lambda hit: (-hit.confidence, hit.chunk.anchor))
        return hits[: min(top_k, len(hits))]


class IdentityReranker:
    """Preserve first-stage order; calibrate confidence with content coverage."""

    def rerank(
        self,
        query: str,
        candidates: Sequence[Candidate],
        top_k: int,
    ) -> list[RankedChunk]:
        if not query.strip():
            raise ValueError("query must not be empty")
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        seen: set[str] = set()
        hits: list[RankedChunk] = []
        for candidate in candidates:
            anchor = candidate.chunk.anchor
            if anchor in seen:
                raise ValueError(f"duplicate candidate anchor: {anchor!r}")
            seen.add(anchor)
            hits.append(
                RankedChunk(
                    chunk=candidate.chunk,
                    confidence=_clamp(coverage(query, candidate.chunk.index_text())),
                    raw_score=candidate.score,
                    retrieval_rank=candidate.retrieval_rank,
                )
            )
        return hits[: min(top_k, len(hits))]


def build_feature_groups(
    groups: Sequence[TrainingGroup],
    extractor: FeatureExtractor,
) -> tuple[FeatureGroup, ...]:
    """Convert resolved training groups into feature vectors for training."""
    result: list[FeatureGroup] = []
    for group in groups:
        samples: list[FeatureSample] = []
        for chunk, relevance in group.candidates:
            samples.append(
                (extractor.features(group.query, chunk), float(relevance))
            )
        result.append(tuple(samples))
    return tuple(result)
