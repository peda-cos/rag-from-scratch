import math

import pytest

from hybrid.bm25 import BM25Index


def test_bm25_matches_hand_computed_scores() -> None:
    index = BM25Index(k1=1.5, b=0.75, field_weights={"body": 1.0})
    index.add("longer", {"body": "alpha beta beta"})
    index.add("shorter", {"body": "alpha gamma"})

    hits = index.search("alpha")
    assert [hit.doc_id for hit in hits] == ["shorter", "longer"]
    assert hits[0].score == pytest.approx(0.20035335911423582)
    assert hits[1].score == pytest.approx(0.1672674832972061)


def test_idf_stays_positive_for_term_in_every_document() -> None:
    index = BM25Index(field_weights={"body": 1.0})
    index.add("a", {"body": "common"})
    index.add("b", {"body": "common"})

    hits = index.search("common")
    assert len(hits) == 2
    assert all(hit.score > 0.0 for hit in hits)


def test_field_weight_boosts_symbol_match_over_body_match() -> None:
    index = BM25Index(field_weights={"symbol": 3.0, "body": 1.0})
    index.add("body-doc", {"body": "alpha"})
    index.add("symbol-doc", {"symbol": "alpha"})

    hits = index.search("alpha")
    assert [hit.doc_id for hit in hits] == ["symbol-doc", "body-doc"]
    assert hits[0].score == pytest.approx(0.2701060100651179)
    assert hits[1].score == pytest.approx(0.23525362166961883)


def test_b_controls_length_normalization() -> None:
    flat = BM25Index(k1=1.5, b=0.0, field_weights={"body": 1.0})
    normalized = BM25Index(k1=1.5, b=0.75, field_weights={"body": 1.0})
    for index in (flat, normalized):
        index.add("short", {"body": "alpha"})
        index.add("long", {"body": "alpha filler filler filler"})

    flat_scores = {hit.doc_id: hit.score for hit in flat.search("alpha")}
    assert math.isclose(flat_scores["short"], flat_scores["long"])

    normalized_scores = {
        hit.doc_id: hit.score for hit in normalized.search("alpha")
    }
    assert normalized_scores["short"] > normalized_scores["long"]


def test_bm25_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="k1"):
        BM25Index(k1=-1.0)
    with pytest.raises(ValueError, match="b must"):
        BM25Index(b=1.1)
    with pytest.raises(ValueError, match="field weight"):
        BM25Index(field_weights={"body": 0.0})

    index = BM25Index(field_weights={"body": 1.0})
    index.add("a", {"body": "alpha"})
    with pytest.raises(ValueError, match="duplicate"):
        index.add("a", {"body": "beta"})
    with pytest.raises(ValueError, match="unknown field"):
        index.add("b", {"symbol": "beta"})
    with pytest.raises(ValueError, match="limit"):
        index.search("alpha", limit=0)


def test_empty_and_out_of_vocabulary_searches_return_empty() -> None:
    empty = BM25Index()
    assert empty.search("anything") == []

    index = BM25Index(field_weights={"body": 1.0})
    index.add("a", {"body": "alpha"})
    assert index.search("") == []
    assert index.search("not-present") == []
