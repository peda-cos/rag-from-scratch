"""Optional OpenAI-compatible embedding adapter; never used by the tests offline."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from typing import Any
from urllib.request import Request, urlopen

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "text-embedding-3-small"
Post = Callable[[Request, float], bytes]


def _post(request: Request, timeout: float) -> bytes:
    with urlopen(request, timeout=timeout) as response:
        data: bytes = response.read()
        return data


class OpenAICompatibleEmbedder:
    """Minimal single-input client for an OpenAI-compatible /embeddings endpoint."""

    def __init__(
        self,
        api_key: str,
        *,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 60.0,
        post: Post | None = None,
    ) -> None:
        if not api_key:
            raise RuntimeError("an embedding API key is required")
        self._api_key = api_key
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._post = _post if post is None else post

    @classmethod
    def from_env(cls) -> OpenAICompatibleEmbedder:
        api_key = os.environ.get("EMBEDDING_API_KEY") or os.environ.get(
            "OPENAI_API_KEY"
        )
        if not api_key:
            raise RuntimeError(
                "set EMBEDDING_API_KEY or OPENAI_API_KEY to use --embedder provider"
            )
        return cls(
            api_key,
            model=os.environ.get("EMBEDDING_MODEL", DEFAULT_MODEL),
            base_url=os.environ.get("EMBEDDING_BASE_URL", DEFAULT_BASE_URL),
        )

    def __call__(self, text: str) -> list[float]:
        body = json.dumps({"model": self._model, "input": text}).encode("utf-8")
        request = Request(
            f"{self._base_url}/embeddings",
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
        except (OSError, ValueError) as error:
            raise RuntimeError(f"embedding request failed: {error}") from error
        try:
            embedding = payload["data"][0]["embedding"]
        except (KeyError, IndexError, TypeError) as error:
            raise RuntimeError(
                "embedding response did not contain data[0].embedding"
            ) from error
        if not isinstance(embedding, list) or not embedding:
            raise RuntimeError("embedding response contained an empty vector")
        try:
            return [float(value) for value in embedding]
        except (TypeError, ValueError) as error:
            raise RuntimeError("embedding response contained a non-numeric value") from error
