from __future__ import annotations

import json

import pytest

from pipeline.chunking import Chunker
from pipeline.provider import (
    OpenAICompatibleGenerator,
    UrllibChatTransport,
    build_prompt,
)
from pipeline.text import REFUSAL
from pipeline.types import Document, RankedChunk


class FakeTransport:
    def __init__(self, answer: str = "The alpha token is present. [doc-a:0]") -> None:
        self.answer = answer
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.answer


def _ranked() -> tuple[RankedChunk, ...]:
    chunks = Chunker(target_chars=500).chunk_documents(
        (Document("doc-a", "Alpha", "The alpha token is present.", "A"),)
    )
    return (RankedChunk(chunks[0], 0.9, 1.0, 1),)


def test_build_prompt_contains_question_and_anchors() -> None:
    prompt = build_prompt("what is the alpha token", _ranked())
    assert "what is the alpha token" in prompt
    assert "[doc-a:0]" in prompt
    assert "I do not know" in prompt
    assert prompt.rstrip().endswith("Answer:")


def test_provider_generator_returns_transport_content() -> None:
    transport = FakeTransport()
    generator = OpenAICompatibleGenerator(transport)
    answer = generator.generate("what is the alpha token", _ranked())
    assert answer == transport.answer
    assert len(transport.prompts) == 1
    assert "what is the alpha token" in transport.prompts[0]


def test_provider_generator_refuses_without_calling_transport() -> None:
    transport = FakeTransport()
    generator = OpenAICompatibleGenerator(transport, refuse_threshold=0.95)
    assert generator.generate("alpha", _ranked()) == REFUSAL
    assert generator.generate("alpha", ()) == REFUSAL
    assert transport.prompts == []


def test_from_env_reads_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-only-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("RAG69_MODEL", "test-model")
    generator = OpenAICompatibleGenerator.from_env(refuse_threshold=0.6)
    assert isinstance(generator, OpenAICompatibleGenerator)
    assert generator.refuse_threshold == 0.6
    assert generator.transport.model == "test-model"  # type: ignore[attr-defined]


def test_from_env_missing_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("RAG69_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        OpenAICompatibleGenerator.from_env()


def test_urllib_transport_validates_constructor() -> None:
    with pytest.raises(ValueError):
        UrllibChatTransport("", "key", "model")
    with pytest.raises(ValueError):
        UrllibChatTransport("https://example.invalid", "", "model")
    with pytest.raises(ValueError):
        UrllibChatTransport("https://example.invalid", "key", "")
    with pytest.raises(ValueError):
        UrllibChatTransport("https://example.invalid", "key", "model", timeout=0)


class _FakeResponse:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def read(self) -> bytes:
        return self.payload


def test_urllib_transport_parses_completion(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = json.dumps(
        {"choices": [{"message": {"content": "grounded answer"}}]}
    ).encode()
    monkeypatch.setattr(
        "urllib.request.urlopen", lambda *_args, **_kwargs: _FakeResponse(payload)
    )
    transport = UrllibChatTransport("https://example.invalid/v1", "key", "model")
    assert transport.complete("prompt") == "grounded answer"


def test_urllib_transport_rejects_malformed_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda *_args, **_kwargs: _FakeResponse(b'{"choices": []}'),
    )
    transport = UrllibChatTransport("https://example.invalid/v1", "key", "model")
    with pytest.raises(RuntimeError, match="no choices"):
        transport.complete("prompt")


def test_build_prompt_validation() -> None:
    with pytest.raises(ValueError):
        build_prompt("", _ranked())
    with pytest.raises(ValueError):
        build_prompt("alpha", ())
