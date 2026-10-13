from __future__ import annotations

from dataclasses import dataclass

import pytest

from pipeline.chunking import Chunker
from pipeline.rerank import (
    FEATURE_NAMES,
    N_FEATURES,
    CrossEncoder,
    CrossEncoderReranker,
    CrossEncoderScorer,
    FeatureExtractor,
    IdentityReranker,
    build_feature_groups,
)
from pipeline.types import Candidate, Chunk, Document, TrainingGroup


def _chunks() -> tuple[Chunk, ...]:
    return Chunker(target_chars=500).chunk_documents(
        (
            Document(
                "alpha",
                "Alpha token",
                "The alpha token is the answer sentence. Nothing else.",
                "TOKEN_ALPHA",
            ),
            Document(
                "beta",
                "Beta token",
                "A different beta sentence mentions shared words.",
                "TOKEN_BETA",
            ),
        )
    )


def _candidate(chunk: Chunk, rank: int, score: float = 1.0) -> Candidate:
    return Candidate(chunk, score, rank, rank, rank)


def test_feature_names_and_bounds() -> None:
    chunks = _chunks()
    extractor = FeatureExtractor(chunks)
    assert extractor.size == N_FEATURES == len(FEATURE_NAMES)
    for chunk in chunks:
        features = extractor.features("alpha token", chunk)
        assert len(features) == N_FEATURES
        assert all(0.0 <= value <= 1.0 for value in features)


def test_relevant_chunk_has_higher_coverage() -> None:
    chunks = _chunks()
    extractor = FeatureExtractor(chunks)
    alpha = next(chunk for chunk in chunks if chunk.doc_id == "alpha")
    beta = next(chunk for chunk in chunks if chunk.doc_id == "beta")
    alpha_features = extractor.features("alpha token", alpha)
    beta_features = extractor.features("alpha token", beta)
    assert alpha_features[0] > beta_features[0]
    assert alpha_features[2] > beta_features[2]


def _synthetic_groups() -> tuple[tuple[tuple[tuple[float, ...], float], ...], ...]:
    relevant = tuple([1.0] + [0.0] * (N_FEATURES - 1))
    irrelevant = tuple([0.0, 1.0] + [0.0] * (N_FEATURES - 2))
    medium = tuple([0.5, 0.5] + [0.0] * (N_FEATURES - 2))
    return (
        ((relevant, 1.0), (medium, 0.25), (irrelevant, 0.0)),
        ((relevant, 1.0), (irrelevant, 0.0)),
    )


def test_training_loss_decreases() -> None:
    encoder = CrossEncoder(seed=69)
    history = encoder.train(_synthetic_groups(), epochs=80, lr=0.1)
    assert len(history) == 80
    assert history[-1] < history[0]


def test_training_is_deterministic() -> None:
    first = CrossEncoder(seed=7)
    second = CrossEncoder(seed=7)
    first.train(_synthetic_groups(), epochs=40)
    second.train(_synthetic_groups(), epochs=40)
    features = [0.8] + [0.1] * (N_FEATURES - 1)
    assert first.predict(features) == pytest.approx(second.predict(features))


def test_training_validates_groups() -> None:
    encoder = CrossEncoder()
    one = ((tuple([1.0] * N_FEATURES), 1.0),)
    with pytest.raises(ValueError, match="at least two candidates"):
        encoder.train((one,), epochs=1)
    equal = (
        (tuple([1.0] * N_FEATURES), 1.0),
        (tuple([0.0] * N_FEATURES), 1.0),
    )
    with pytest.raises(ValueError, match="distinct relevance"):
        encoder.train((equal,), epochs=1)
    wrong = (
        (tuple([1.0] * 3), 1.0),
        (tuple([0.0] * 3), 0.0),
    )
    with pytest.raises(ValueError, match="expected"):
        encoder.train((wrong,), epochs=1)


@dataclass
class _FakeScorer:
    def scores(
        self, _query: str, chunks: tuple[Chunk, ...] | list[Chunk]
    ) -> list[tuple[float, float]]:
        return [
            (0.9 if chunk.doc_id == "alpha" else 0.1, 1.0)
            for chunk in chunks
        ]


def test_cross_encoder_reranker_sorts_and_truncates() -> None:
    chunks = _chunks()
    alpha = next(chunk for chunk in chunks if chunk.doc_id == "alpha")
    beta = next(chunk for chunk in chunks if chunk.doc_id == "beta")
    reranker = CrossEncoderReranker(_FakeScorer())  # type: ignore[arg-type]
    ranked = reranker.rerank(
        "alpha", [_candidate(beta, 1), _candidate(alpha, 2)], 1
    )
    assert len(ranked) == 1
    assert ranked[0].chunk.doc_id == "alpha"
    assert ranked[0].confidence == pytest.approx(0.9)


def test_cross_encoder_reranker_rejects_duplicate_candidates() -> None:
    chunk = _chunks()[0]
    reranker = CrossEncoderReranker(_FakeScorer())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="duplicate"):
        reranker.rerank("alpha", [_candidate(chunk, 1), _candidate(chunk, 2)], 1)
    with pytest.raises(ValueError):
        reranker.rerank("alpha", [], 0)


def test_identity_reranker_preserves_order_and_calibrates() -> None:
    chunks = _chunks()
    alpha = next(chunk for chunk in chunks if chunk.doc_id == "alpha")
    beta = next(chunk for chunk in chunks if chunk.doc_id == "beta")
    ranked = IdentityReranker().rerank(
        "alpha token", [_candidate(beta, 1), _candidate(alpha, 2)], 2
    )
    assert [hit.chunk.doc_id for hit in ranked] == ["beta", "alpha"]
    assert ranked[0].confidence < ranked[1].confidence


def test_build_feature_groups_from_training_records() -> None:
    chunks = _chunks()
    extractor = FeatureExtractor(chunks)
    groups = (
        TrainingGroup(
            "alpha token",
            ((chunks[0], 1.0), (chunks[1], 0.0)),
        ),
    )
    built = build_feature_groups(groups, extractor)
    assert len(built) == 1
    assert len(built[0]) == 2
    assert len(built[0][0][0]) == N_FEATURES
    assert built[0][0][1] == 1.0


def test_scorer_returns_one_score_per_chunk() -> None:
    chunks = _chunks()
    extractor = FeatureExtractor(chunks)
    encoder = CrossEncoder()
    encoder.train(_synthetic_groups(), epochs=2)
    scorer = CrossEncoderScorer(encoder, extractor)
    scores = scorer.score("alpha token", chunks)
    assert len(scores) == len(chunks)
    assert all(0.0 <= score <= 1.0 for score in scores)
    assert all(len(item) == 2 for item in scorer.scores("alpha token", chunks))
