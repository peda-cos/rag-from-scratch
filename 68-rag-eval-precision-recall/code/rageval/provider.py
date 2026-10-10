"""Optional OpenAI-compatible judge; injected only in tests."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable
from typing import Any
from urllib.request import Request, urlopen

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-4o-mini"
Post = Callable[[Request, float], bytes]

SUPPORT_PROMPT = """You are grading a RAG answer. Reply with exactly yes or no.
Is the claim supported by the retrieved context?
Claim: {claim}
Context:
{context}
Verdict:"""

RELEVANCE_PROMPT = """You are grading a RAG answer. Reply with exactly yes or no.
Does the answer address the question's intent?
Question: {question}
Answer: {answer}
Verdict:"""


def _post(request: Request, timeout: float) -> bytes:
    with urlopen(request, timeout=timeout) as response:
        data: bytes = response.read()
        return data


def _strip_fence(text: str) -> str:
    cleaned = text.strip()
    if not cleaned.startswith("```"):
        return cleaned
    lines = cleaned.splitlines()[1:]
    if lines and lines[-1].strip().startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines).strip()


class OpenAICompatibleJudge:
    """Minimal chat-completions client implementing the Judge contract."""

    def __init__(
        self,
        api_key: str,
        *,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 60.0,
        post: Post | None = None,
    ) -> None:
        if not api_key.strip():
            raise ValueError("an API key is required")
        if not model.strip():
            raise ValueError("a model name is required")
        cleaned_base = base_url.strip().rstrip("/")
        if not cleaned_base:
            raise ValueError("base_url must not be empty")
        if not math.isfinite(timeout) or timeout <= 0.0:
            raise ValueError("timeout must be finite and positive")
        self._api_key = api_key
        self._model = model
        self._base_url = cleaned_base
        self._timeout = timeout
        self._post = _post if post is None else post

    @classmethod
    def from_env(cls) -> OpenAICompatibleJudge:
        api_key = os.environ.get("RAGEVAL_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "set RAGEVAL_API_KEY or OPENAI_API_KEY to use --judge provider"
            )
        return cls(
            api_key,
            model=os.environ.get("RAGEVAL_MODEL", DEFAULT_MODEL),
            base_url=os.environ.get("RAGEVAL_BASE_URL", DEFAULT_BASE_URL),
        )

    def _complete(self, prompt: str) -> str:
        body = json.dumps(
            {
                "model": self._model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
            }
        ).encode("utf-8")
        request = Request(
            f"{self._base_url}/chat/completions",
            data=body,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            raw = self._post(request, self._timeout)
            payload: Any = json.loads(raw)
        except (OSError, TypeError, ValueError) as error:
            raise RuntimeError(f"judge request failed: {error}") from error
        try:
            content = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as error:
            raise RuntimeError(
                "judge response did not contain choices[0].message.content"
            ) from error
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("judge response contained empty content")
        return _strip_fence(content).strip()

    def _verdict(self, prompt: str) -> bool:
        content = self._complete(prompt)
        first = content.split(maxsplit=1)[0].strip(".,!;:").lower()
        if first == "yes":
            return True
        if first == "no":
            return False
        raise RuntimeError(f"judge returned an unrecognized verdict: {content!r}")

    def supports(self, claim: str, context: str) -> bool:
        return self._verdict(
            SUPPORT_PROMPT.format(claim=claim.strip(), context=context.strip())
        )

    def addresses(self, question: str, answer: str) -> bool:
        return self._verdict(
            RELEVANCE_PROMPT.format(
                question=question.strip(), answer=answer.strip()
            )
        )
