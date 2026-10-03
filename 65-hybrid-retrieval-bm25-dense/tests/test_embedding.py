import math

import pytest

from hybrid.embedding import cosine, mock_embed


def test_mock_embed_is_deterministic_and_normalized() -> None:
    first = mock_embed("upload failure handling")
    second = mock_embed("upload failure handling")
    assert first == second
    assert math.isclose(sum(value * value for value in first), 1.0, rel_tol=1e-12)


def test_mock_embed_returns_zero_for_stopwords_and_empty_text() -> None:
    assert mock_embed("the and of") == [0.0] * 96
    assert mock_embed("") == [0.0] * 96


def test_mock_embed_ranks_shared_tokens_above_unrelated_text() -> None:
    query = mock_embed("upload failure")
    related = mock_embed("upload failure handling")
    unrelated = mock_embed("billing invoice")
    assert cosine(query, related) > cosine(query, unrelated)


def test_cosine_rejects_dimension_mismatch_and_handles_zero_vectors() -> None:
    with pytest.raises(ValueError, match="dimension mismatch"):
        cosine([1.0, 0.0], [1.0, 0.0, 0.0])
    assert cosine([0.0, 0.0], [1.0, 0.0]) == 0.0
    assert math.isclose(cosine([1.0, 0.0], [1.0, 0.0]), 1.0)
    with pytest.raises(ValueError, match="dim"):
        mock_embed("token", dim=0)
