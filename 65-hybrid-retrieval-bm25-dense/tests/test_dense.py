import pytest

from hybrid.dense import DenseIndex


def test_dense_ranks_related_first_and_breaks_ties_by_doc_id() -> None:
    index = DenseIndex()
    index.add("b", "upload failure")
    index.add("a", "upload failure")
    index.add("z", "billing invoice")

    hits = index.search("upload failure", limit=2)
    assert [hit.doc_id for hit in hits] == ["a", "b"]
    assert hits[0].score == pytest.approx(hits[1].score)


def test_dense_rejects_duplicate_ids_and_dimension_mismatch() -> None:
    index = DenseIndex()
    index.add("a", "alpha")
    with pytest.raises(ValueError, match="duplicate"):
        index.add("a", "beta")

    def variable_embed(text: str) -> list[float]:
        return [1.0] * len(text)

    variable = DenseIndex(embed=variable_embed)
    variable.add("one", "x")
    with pytest.raises(ValueError, match="dimension mismatch"):
        variable.add("two", "xy")


def test_dense_rejects_query_dimension_mismatch() -> None:
    def variable_embed(text: str) -> list[float]:
        return [1.0] * (2 if text == "ok" else 3)

    index = DenseIndex(embed=variable_embed)
    index.add("doc", "ok")
    with pytest.raises(ValueError, match="query embedding dimension mismatch"):
        index.search("bad")


def test_dense_empty_and_limit_validation() -> None:
    index = DenseIndex()
    assert index.search("anything") == []
    index.add("a", "alpha")
    with pytest.raises(ValueError, match="limit"):
        index.search("alpha", limit=0)
