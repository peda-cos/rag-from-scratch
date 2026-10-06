"""Fixture integrity: held-out queries, labels, and leak-resistant training."""

from __future__ import annotations

import re
from collections import defaultdict

from rerank import (
    CATEGORIES,
    DEMO_QUERIES,
    DOCUMENT_BY_ID,
    LABELED_QUERIES,
    TRAIN_QUERIES,
    TRAIN_TRIPLES,
)


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _jaccard(left: str, right: str) -> float:
    left_tokens = _tokens(left)
    right_tokens = _tokens(right)
    union = left_tokens | right_tokens
    return len(left_tokens & right_tokens) / len(union) if union else 0.0


def test_training_and_evaluation_queries_are_disjoint() -> None:
    train = set(TRAIN_QUERIES)
    evaluation = {labeled.query for labeled in LABELED_QUERIES}
    assert not train & evaluation, f"shared query: {sorted(train & evaluation)}"


def test_training_queries_have_no_near_duplicate_in_evaluation() -> None:
    for query in TRAIN_QUERIES:
        for labeled in LABELED_QUERIES:
            overlap = _jaccard(query, labeled.query)
            assert overlap < 0.45, (
                f"training query {query!r} overlaps {labeled.query!r} "
                f"at Jaccard {overlap:.3f}"
            )


def test_every_training_group_has_one_positive_and_a_negative() -> None:
    grouped: dict[str, list[float]] = defaultdict(list)
    for triple in TRAIN_TRIPLES:
        grouped[triple.query].append(triple.relevance)
    assert grouped
    for query, relevances in grouped.items():
        assert relevances.count(1.0) == 1, query
        assert relevances.count(0.0) >= 1, query
        assert min(relevances) == 0.0, query
        assert max(relevances) == 1.0, query


def test_training_triples_reference_known_document_text() -> None:
    texts = {document.text() for document in DOCUMENT_BY_ID.values()}
    for triple in TRAIN_TRIPLES:
        assert triple.document in texts
        assert triple.query in set(TRAIN_QUERIES)
        assert 0.0 <= triple.relevance <= 1.0


def test_evaluation_labels_and_categories_are_valid() -> None:
    for labeled in LABELED_QUERIES:
        assert labeled.gold_doc_id in DOCUMENT_BY_ID
        assert labeled.category in CATEGORIES
        assert labeled.query.strip()
    assert DEMO_QUERIES
    assert {labeled.query for labeled in DEMO_QUERIES} <= {
        labeled.query for labeled in LABELED_QUERIES
    }


def test_every_document_is_used_somewhere_in_the_fixture() -> None:
    mentioned = {labeled.gold_doc_id for labeled in LABELED_QUERIES}
    for triple in TRAIN_TRIPLES:
        mentioned.update(
            doc_id
            for doc_id, document in DOCUMENT_BY_ID.items()
            if document.text() == triple.document
        )
    assert mentioned == set(DOCUMENT_BY_ID)
