import json
from urllib.request import Request

import pytest

from hybrid.provider import OpenAICompatibleEmbedder


def test_provider_builds_request_and_parses_embedding() -> None:
    captured: dict[str, object] = {}

    def fake_post(request: Request, timeout: float) -> bytes:
        captured["url"] = request.full_url
        captured["body"] = request.data
        captured["timeout"] = timeout
        captured["auth"] = request.get_header("Authorization")
        return b'{"data": [{"embedding": [0.1, 0.2, 0.3]}]}'

    embedder = OpenAICompatibleEmbedder(
        "test_only_key",
        model="test-model",
        base_url="http://example.invalid/v1/",
        timeout=12.0,
        post=fake_post,
    )
    vector = embedder("hello world")

    assert vector == [0.1, 0.2, 0.3]
    assert captured["url"] == "http://example.invalid/v1/embeddings"
    assert captured["timeout"] == 12.0
    assert captured["auth"] == "Bearer test_only_key"
    payload = json.loads(captured["body"])
    assert payload == {"model": "test-model", "input": "hello world"}


def test_provider_rejects_malformed_payloads() -> None:
    embedder = OpenAICompatibleEmbedder(
        "test_only_key", post=lambda _request, _timeout: b'{"data": []}'
    )
    with pytest.raises(RuntimeError, match=r"data\[0\]"):
        embedder("hello")

    empty = OpenAICompatibleEmbedder(
        "test_only_key",
        post=lambda _request, _timeout: b'{"data": [{"embedding": []}]}',
    )
    with pytest.raises(RuntimeError, match="empty vector"):
        empty("hello")


def test_provider_wraps_transport_errors() -> None:
    def broken_post(_request: Request, _timeout: float) -> bytes:
        raise OSError("connection refused")

    embedder = OpenAICompatibleEmbedder(
        "test_only_key", post=broken_post
    )
    with pytest.raises(RuntimeError, match="embedding request failed"):
        embedder("hello")


def test_provider_from_env_requires_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EMBEDDING_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="EMBEDDING_API_KEY"):
        OpenAICompatibleEmbedder.from_env()
