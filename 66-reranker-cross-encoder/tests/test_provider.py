"""Offline tests for the optional TEI reranker adapter."""

from __future__ import annotations

import json
from urllib.request import Request

import pytest

from rerank import TeiReranker


def test_score_restores_input_order_and_sends_expected_request() -> None:
    seen: dict[str, object] = {}

    def post(request: Request, timeout: float) -> bytes:
        data = request.data
        assert isinstance(data, bytes)
        seen["url"] = request.full_url
        seen["headers"] = dict(request.headers)
        seen["payload"] = json.loads(data)
        seen["timeout"] = timeout
        return json.dumps(
            [
                {"index": 2, "score": -1.5},
                {"index": 0, "score": 0.25},
                {"index": 1, "score": 2.0},
            ]
        ).encode()

    reranker = TeiReranker(
        "http://localhost:8089/",
        api_key="test_only_key",
        timeout=2.5,
        post=post,
    )
    assert reranker.score("why 403", ["doc a", "doc b", "doc c"]) == [
        0.25,
        2.0,
        -1.5,
    ]
    assert seen["url"] == "http://localhost:8089/rerank"
    assert seen["payload"] == {
        "query": "why 403",
        "texts": ["doc a", "doc b", "doc c"],
        "truncate": True,
        "raw_scores": True,
    }
    headers = seen["headers"]
    assert isinstance(headers, dict)
    assert headers["Authorization"] == "Bearer test_only_key"
    assert headers["Content-type"] == "application/json"
    assert seen["timeout"] == 2.5


def test_empty_batch_does_not_call_the_provider() -> None:
    def post(request: Request, timeout: float) -> bytes:
        raise AssertionError("provider must not be called for an empty batch")

    assert TeiReranker("http://localhost:8089", post=post).score("q", []) == []


def test_invalid_configuration_is_rejected() -> None:
    with pytest.raises(ValueError, match="base_url"):
        TeiReranker(" ")
    with pytest.raises(ValueError, match="timeout"):
        TeiReranker("http://localhost:8089", timeout=0)


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (b"{}", "JSON list"),
        (b'[{"index": 4, "score": 1.0}]', "out of range"),
        (b'[{"index": 0, "score": 1}, {"index": 0, "score": 2}]', "duplicate"),
        (b'[{"index": 0, "score": "high"}]', "not numeric"),
        (b'[{"index": 0, "score": NaN}]', "non-finite"),
        (b'[]', "missing"),
    ],
)
def test_malformed_responses_are_rejected(payload: bytes, message: str) -> None:
    reranker = TeiReranker(
        "http://localhost:8089", post=lambda request, timeout: payload
    )
    with pytest.raises(RuntimeError, match=message):
        reranker.score("q", ["doc a"])


def test_transport_and_json_errors_are_wrapped() -> None:
    def failing(request: Request, timeout: float) -> bytes:
        raise OSError("connection refused")

    reranker = TeiReranker("http://localhost:8089", post=failing)
    with pytest.raises(RuntimeError, match="rerank request failed"):
        reranker.score("q", ["doc a"])

    broken = TeiReranker(
        "http://localhost:8089", post=lambda request, timeout: b"not json"
    )
    with pytest.raises(RuntimeError, match="rerank request failed"):
        broken.score("q", ["doc a"])


def test_from_env_requires_a_base_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RERANK_BASE_URL", raising=False)
    with pytest.raises(RuntimeError, match="RERANK_BASE_URL"):
        TeiReranker.from_env()

    monkeypatch.setenv("RERANK_BASE_URL", "http://localhost:8089/")
    monkeypatch.setenv("RERANK_API_KEY", "test_only_key")
    reranker = TeiReranker.from_env()
    assert reranker._base_url == "http://localhost:8089"
    assert reranker._api_key == "test_only_key"
