"""Optional OpenAI-compatible citation generator; the mock remains the default."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from collections.abc import Sequence
from typing import Protocol, cast

from .text import REFUSAL
from .types import RankedChunk


class ChatTransport(Protocol):
    """Minimal chat-completion transport, injectable in tests."""

    def complete(self, prompt: str) -> str: ...


def build_prompt(question: str, ranked: Sequence[RankedChunk]) -> str:
    if not question.strip():
        raise ValueError("question must not be empty")
    if not ranked:
        raise ValueError("at least one ranked chunk is required")
    snippets = "\n".join(
        f"{index}. [{hit.chunk.anchor}] {hit.chunk.text}"
        for index, hit in enumerate(ranked, start=1)
    )
    return (
        "You are answering a question using only the snippets below.\n"
        "Cite every claim with the anchor in parentheses.\n"
        'If the snippets do not answer the question, say "I do not know".\n'
        "\n"
        f"Question: {question}\n"
        "\n"
        "Snippets:\n"
        f"{snippets}\n"
        "\n"
        "Answer:"
    )


class UrllibChatTransport:
    """Standard-library POST to an OpenAI-compatible chat endpoint."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        *,
        timeout: float = 30.0,
    ) -> None:
        if not base_url.strip():
            raise ValueError("base_url must not be empty")
        if not api_key.strip():
            raise ValueError("api_key must not be empty")
        if not model.strip():
            raise ValueError("model must not be empty")
        if timeout <= 0.0:
            raise ValueError("timeout must be positive")
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    def complete(self, prompt: str) -> str:
        if not prompt.strip():
            raise ValueError("prompt must not be empty")
        payload = json.dumps(
            {
                "model": self.model,
                "temperature": 0,
                "messages": [{"role": "user", "content": prompt}],
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            self.url,
            data=payload,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read().decode("utf-8")
        except (urllib.error.URLError, urllib.error.HTTPError, OSError) as error:
            raise RuntimeError(f"chat completion request failed: {error}") from error
        try:
            parsed: object = json.loads(raw)
        except json.JSONDecodeError as error:
            raise RuntimeError("chat completion returned malformed JSON") from error
        if not isinstance(parsed, dict):
            raise RuntimeError("chat completion response must be an object")
        payload_object = cast(dict[str, object], parsed)
        choices = payload_object.get("choices")
        if not isinstance(choices, list) or not choices:
            raise RuntimeError("chat completion response has no choices")
        first = choices[0]
        if not isinstance(first, dict):
            raise RuntimeError("chat completion choice must be an object")
        message = cast(dict[str, object], first).get("message")
        if not isinstance(message, dict):
            raise RuntimeError("chat completion choice has no message")
        content = cast(dict[str, object], message).get("content")
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("chat completion returned empty content")
        return content.strip()


class OpenAICompatibleGenerator:
    """Prompt-bound generator with the same refusal policy as the mock."""

    def __init__(
        self,
        transport: ChatTransport,
        *,
        refuse_threshold: float = 0.0,
    ) -> None:
        self.transport = transport
        self.refuse_threshold = refuse_threshold

    def generate(self, question: str, ranked: Sequence[RankedChunk]) -> str:
        if not question.strip():
            raise ValueError("question must not be empty")
        if not ranked:
            return REFUSAL
        if ranked[0].confidence < self.refuse_threshold:
            return REFUSAL
        answer = self.transport.complete(build_prompt(question, ranked)).strip()
        if not answer:
            raise RuntimeError("provider returned an empty answer")
        return answer

    @classmethod
    def from_env(
        cls, *, refuse_threshold: float = 0.0
    ) -> OpenAICompatibleGenerator:
        api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get(
            "RAG69_API_KEY"
        )
        if not api_key:
            raise RuntimeError(
                "set OPENAI_API_KEY or RAG69_API_KEY to use --generator provider"
            )
        base_url = os.environ.get(
            "OPENAI_BASE_URL", "https://api.openai.com/v1"
        )
        model = os.environ.get("RAG69_MODEL", "gpt-4o-mini")
        return cls(
            UrllibChatTransport(base_url, api_key, model),
            refuse_threshold=refuse_threshold,
        )
