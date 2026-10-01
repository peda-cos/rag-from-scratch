import math

import pytest

from chunking.embedding import cosine, mock_embed, tokenize


def test_mock_embed_is_deterministic_and_l2_normalized() -> None:
    first = mock_embed("budget abort threshold", dim=128)
    second = mock_embed("budget abort threshold", dim=128)
    assert first == second
    assert math.isclose(sum(value * value for value in first), 1.0, rel_tol=1e-9)
    assert mock_embed("", dim=8) == [0.0] * 8
    assert tokenize("The budget-abort threshold, 0.15!") == [
        "budget-abort",
        "threshold",
        "0.15",
    ]


def test_mock_embed_ranks_related_text_above_unrelated() -> None:
    query = mock_embed("cache warmup seconds")
    related = mock_embed("Cache warmup completes in 90 seconds.")
    unrelated = mock_embed("Schedule freeze exception for security fixes.")
    assert cosine(query, related) > cosine(query, unrelated)


def test_cosine_rejects_dimension_mismatch_and_handles_zero_vector() -> None:
    with pytest.raises(ValueError, match="dimension mismatch"):
        cosine([1.0, 0.0], [1.0, 0.0, 0.0])
    assert cosine([0.0, 0.0], [1.0, 0.0]) == 0.0
    assert math.isclose(cosine([1.0, 0.0], [1.0, 0.0]), 1.0)
