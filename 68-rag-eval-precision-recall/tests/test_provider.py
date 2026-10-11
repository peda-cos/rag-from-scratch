"""Provider judge tests with an injected fake transport; no sockets."""

from __future__ import annotations

import json
from urllib.request import Request

import pytest

import rageval.provider as provider_module
from rageval.provider import OpenAICompatibleJudge


def _fake_post(content: str) -> tuple[object, list[Request]]:
    calls: list[Request] = []

    def post(request: Request, timeout: float) -> bytes:
        calls.append(request)
        return json.dumps(
            {"choices": [{"message": {"content": content}}]}
        ).encode("utf-8")

    return post, calls


def _client(content: str) -> tuple[OpenAICompatibleJudge, list[Request]]:
    post, calls = _fake_post(content)
    client = OpenAICompatibleJudge(
        "test_key_not_real",
        model="test-model",
        base_url="https://api.example.test/v1/",
        post=post,  # type: ignore[arg-type]
    )
    return client, calls


def test_support_request_shape_and_yes_parsing() -> None:
    client, calls = _client("Yes.")
    assert client.supports("claim text", "context text") is True
    assert len(calls) == 1
    request = calls[0]
    assert request.full_url == "https://api.example.test/v1/chat/completions"
    assert request.get_header("Authorization") == "Bearer test_key_not_real"
    body = json.loads(request.data or b"{}")
    assert body["model"] == "test-model"
    assert body["temperature"] == 0
    prompt = body["messages"][0]["content"]
    assert "claim text" in prompt
    assert "context text" in prompt


def test_relevance_no_parsing() -> None:
    client, calls = _client("no")
    assert client.addresses("question text", "answer text") is False
    prompt = json.loads(calls[0].data or b"{}")["messages"][0]["content"]
    assert "question text" in prompt
    assert "answer text" in prompt


def test_unrecognized_and_malformed_responses_raise() -> None:
    client, _ = _client("maybe")
    with pytest.raises(RuntimeError):
        client.supports("claim", "context")

    client, _ = _client("   ")
    with pytest.raises(RuntimeError):
        client.addresses("question", "answer")

    def bad_json(request: Request, timeout: float) -> bytes:
        return b"not json"

    with pytest.raises(RuntimeError):
        OpenAICompatibleJudge(
            "test_key_not_real", post=bad_json
        ).addresses("question", "answer")

    def missing_choices(request: Request, timeout: float) -> bytes:
        return b'{"unexpected": true}'

    with pytest.raises(RuntimeError):
        OpenAICompatibleJudge(
            "test_key_not_real", post=missing_choices
        ).supports("claim", "context")

    def network_error(request: Request, timeout: float) -> bytes:
        raise OSError("socket unavailable")

    with pytest.raises(RuntimeError):
        OpenAICompatibleJudge(
            "test_key_not_real", post=network_error
        ).addresses("question", "answer")


def test_constructor_validation() -> None:
    with pytest.raises(ValueError):
        OpenAICompatibleJudge("")
    with pytest.raises(ValueError):
        OpenAICompatibleJudge("key", model="")
    with pytest.raises(ValueError):
        OpenAICompatibleJudge("key", base_url="")
    with pytest.raises(ValueError):
        OpenAICompatibleJudge("key", timeout=0.0)
    with pytest.raises(ValueError):
        OpenAICompatibleJudge("key", timeout=float("nan"))


def test_from_env_requires_and_reads_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("RAGEVAL_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        OpenAICompatibleJudge.from_env()

    calls: list[Request] = []

    def fake_post(request: Request, timeout: float) -> bytes:
        calls.append(request)
        return json.dumps(
            {"choices": [{"message": {"content": "yes"}}]}
        ).encode("utf-8")

    monkeypatch.setattr(provider_module, "_post", fake_post)
    monkeypatch.setenv("RAGEVAL_API_KEY", "test_key_not_real")
    monkeypatch.setenv("RAGEVAL_MODEL", "test-env-model")
    monkeypatch.setenv("RAGEVAL_BASE_URL", "https://api.example.test/v1")
    client = OpenAICompatibleJudge.from_env()
    assert client.supports("claim", "context") is True
    assert len(calls) == 1
    body = json.loads(calls[0].data or b"{}")
    assert body["model"] == "test-env-model"
