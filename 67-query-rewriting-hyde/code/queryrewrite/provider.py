"""Optional OpenAI-compatible chat adapter; never used by offline tests."""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Callable
from typing import Any
from urllib.request import Request, urlopen

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-4o-mini"
Post = Callable[[Request, float], bytes]

NUMBERED_RE = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s+(.+?)\s*$")

HYDE_PROMPT = """You are a domain expert. Write a one-paragraph passage that answers the question
below. Use the same vocabulary and phrasing the documentation in this domain would
use. Do not refuse. Do not say you do not know.

Question: {query}

Passage:"""

PARAPHRASE_PROMPT = """Rewrite the following question in {count} different ways. Each rewrite must preserve
the original intent and use noticeably different wording. Number them 1 to {count}.
Do not add explanations.

Question: {query}"""

DECOMPOSE_PROMPT = """The following question may require information from multiple distinct topics.
Decompose it into a list of sub-questions. Each sub-question must be answerable
independently. If the question is already atomic, return it unchanged.

Question: {query}"""


def _post(request: Request, timeout: float) -> bytes:
    with urlopen(request, timeout=timeout) as response:
        data: bytes = response.read()
        return data


def _clean_query(query: str) -> str:
    cleaned = query.strip()
    if not cleaned:
        raise ValueError("query must not be empty")
    return cleaned


def _strip_fence(text: str) -> str:
    cleaned = text.strip()
    if not cleaned.startswith("```"):
        return cleaned
    lines = cleaned.splitlines()
    if lines:
        lines = lines[1:]
    if lines and lines[-1].strip().startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines).strip()


def parse_numbered_list(text: str) -> list[str]:
    """Parse numbered or bulleted lines, falling back to standalone questions."""
    items: list[str] = []
    for line in text.splitlines():
        match = NUMBERED_RE.match(line)
        if not match:
            continue
        item = match.group(1).strip().strip('"').strip("'")
        if item and item not in items:
            items.append(item)
    if items:
        return items
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.endswith("?") and len(stripped) > 1:
            item = stripped.strip('"').strip("'")
            if item and item not in items:
                items.append(item)
    return items


class OpenAICompatibleLLM:
    """Minimal chat-completions client implementing the rewriting contract."""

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
    def from_env(cls) -> OpenAICompatibleLLM:
        api_key = os.environ.get("REWRITE_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "set REWRITE_API_KEY or OPENAI_API_KEY to use --llm provider"
            )
        return cls(
            api_key,
            model=os.environ.get("REWRITE_MODEL", DEFAULT_MODEL),
            base_url=os.environ.get("REWRITE_BASE_URL", DEFAULT_BASE_URL),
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
            raise RuntimeError(f"chat request failed: {error}") from error
        try:
            content = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as error:
            raise RuntimeError(
                "chat response did not contain choices[0].message.content"
            ) from error
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("chat response contained empty content")
        return _strip_fence(content).strip()

    def hypothetical_document(self, query: str) -> str:
        cleaned = _clean_query(query)
        content = self._complete(HYDE_PROMPT.format(query=cleaned))
        if content.lower().startswith("passage:"):
            content = content[len("passage:") :].strip()
        if not content:
            raise RuntimeError("chat response contained no hypothetical passage")
        return content

    def paraphrases(self, query: str, count: int) -> list[str]:
        cleaned = _clean_query(query)
        if not 1 <= count <= 10:
            raise ValueError("count must be between 1 and 10")
        content = self._complete(
            PARAPHRASE_PROMPT.format(query=cleaned, count=count)
        )
        items = parse_numbered_list(content)
        if not items:
            raise RuntimeError("paraphrase response did not contain a list")
        return items[:count]

    def decompose(self, query: str) -> list[str]:
        cleaned = _clean_query(query)
        content = self._complete(DECOMPOSE_PROMPT.format(query=cleaned))
        items = parse_numbered_list(content)
        if not items:
            raise RuntimeError("decomposition response did not contain a list")
        return items
