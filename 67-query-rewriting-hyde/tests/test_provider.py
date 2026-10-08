"""OpenAI-compatible adapter tests with an injected fake transport."""

from __future__ import annotations

import json
from urllib.request import Request

import pytest

import queryrewrite.provider as provider_module
from queryrewrite.provider import OpenAICompatibleLLM, parse_numbered_list


def _fake_post(content: str) -> tuple[object, list[Request]]:
    calls: list[Request] = []

    def post(request: Request, timeout: float) -> bytes:
        calls.append(request)
        return json.dumps(
            {"choices": [{"message": {"content": content}}]}
        ).encode("utf-8")

    return post, calls


def _client(content: str) -> tuple[OpenAICompatibleLLM, list[Request]]:
    post, calls = _fake_post(content)
    client = OpenAICompatibleLLM(
        "test_key_not_real",
        model="test-model",
        base_url="https://api.example.test/v1/",
        post=post,  # type: ignore[arg-type]
    )
    return client, calls


def test_parse_numbered_and_bulleted_lists() -> None:
    text = "1. alpha\n2) beta\n- gamma\n* delta\n• epsilon\nprose here"
    assert parse_numbered_list(text) == [
        "alpha",
        "beta",
        "gamma",
        "delta",
        "epsilon",
    ]
    assert parse_numbered_list("what is alpha?\nwhy beta?") == [
        "what is alpha?",
        "why beta?",
    ]
    assert parse_numbered_list("no list here") == []


def test_hypothetical_prompt_and_request_shape() -> None:
    client, calls = _client("```\nPassage: A plausible passage.\n```")
    result = client.hypothetical_document("why does an upload return 403?")
    assert result == "A plausible passage."
    assert len(calls) == 1
    request = calls[0]
    assert request.full_url == "https://api.example.test/v1/chat/completions"
    assert request.get_header("Authorization") == "Bearer test_key_not_real"
    assert request.data is not None
    body = json.loads(request.data)
    assert body["model"] == "test-model"
    assert body["temperature"] == 0
    prompt = body["messages"][0]["content"]
    assert "domain expert" in prompt
    assert "why does an upload return 403?" in prompt


def test_paraphrase_and_decomposition_parsing() -> None:
    client, _ = _client("1. alpha\n2. beta\n3. gamma\n4. delta")
    assert client.paraphrases("question", 2) == ["alpha", "beta"]
    client, _ = _client("1. first sub-question?\n2. second sub-question?")
    assert client.decompose("question") == [
        "first sub-question?",
        "second sub-question?",
    ]


def test_empty_and_malformed_responses_raise() -> None:
    client, _ = _client("   ")
    with pytest.raises(RuntimeError):
        client.hypothetical_document("question")
    client, _ = _client("Here is a paragraph without a list.")
    with pytest.raises(RuntimeError):
        client.paraphrases("question", 3)
    with pytest.raises(RuntimeError):
        client.decompose("question")

    def bad_post(request: Request, timeout: float) -> bytes:
        return b"not json"

    bad = OpenAICompatibleLLM("test_key_not_real", post=bad_post)
    with pytest.raises(RuntimeError):
        bad.hypothetical_document("question")


def test_constructor_validation() -> None:
    with pytest.raises(ValueError):
        OpenAICompatibleLLM("")
    with pytest.raises(ValueError):
        OpenAICompatibleLLM("key", model="")
    with pytest.raises(ValueError):
        OpenAICompatibleLLM("key", base_url="")
    with pytest.raises(ValueError):
        OpenAICompatibleLLM("key", timeout=0.0)
    client = OpenAICompatibleLLM("key", post=lambda request, timeout: b"")
    with pytest.raises(ValueError):
        client.hypothetical_document("   ")
    with pytest.raises(ValueError):
        client.paraphrases("question", 0)


def test_from_env_requires_and_reads_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("REWRITE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        OpenAICompatibleLLM.from_env()

    calls: list[Request] = []

    def fake_post(request: Request, timeout: float) -> bytes:
        calls.append(request)
        return json.dumps(
            {"choices": [{"message": {"content": "provider passage"}}]}
        ).encode("utf-8")

    monkeypatch.setattr(provider_module, "_post", fake_post)
    monkeypatch.setenv("REWRITE_API_KEY", "test_key_not_real")
    monkeypatch.setenv("REWRITE_MODEL", "test-env-model")
    monkeypatch.setenv("REWRITE_BASE_URL", "https://api.example.test/v1")
    client = OpenAICompatibleLLM.from_env()
    assert client.hypothetical_document("question") == "provider passage"
    assert len(calls) == 1
    assert calls[0].full_url == "https://api.example.test/v1/chat/completions"
    body = json.loads(calls[0].data or b"{}")
    assert body["model"] == "test-env-model"
