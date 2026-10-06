"""Optional Hugging Face Text Embeddings Inference reranker adapter."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable, Sequence
from typing import Any
from urllib.request import Request, urlopen

Post = Callable[[Request, float], bytes]


def _post(request: Request, timeout: float) -> bytes:
    with urlopen(request, timeout=timeout) as response:
        data: bytes = response.read()
        return data


class TeiReranker:
    """Call a TEI ``/rerank`` endpoint serving a sequence-classification model."""

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str | None = None,
        timeout: float = 10.0,
        post: Post | None = None,
    ) -> None:
        cleaned = base_url.strip().rstrip("/")
        if not cleaned:
            raise ValueError("base_url must not be empty")
        if not math.isfinite(timeout) or timeout <= 0.0:
            raise ValueError("timeout must be finite and positive")
        self._base_url = cleaned
        self._api_key = api_key
        self._timeout = timeout
        self._post = _post if post is None else post

    @classmethod
    def from_env(cls) -> TeiReranker:
        base_url = os.environ.get("RERANK_BASE_URL")
        if not base_url:
            raise RuntimeError(
                "set RERANK_BASE_URL to a TEI reranker endpoint "
                "(for example http://localhost:8089)"
            )
        api_key = os.environ.get("RERANK_API_KEY") or None
        return cls(base_url, api_key=api_key)

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        body = json.dumps(
            {
                "query": query,
                "texts": list(texts),
                "truncate": True,
                "raw_scores": True,
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        request = Request(
            f"{self._base_url}/rerank",
            data=body,
            headers=headers,
            method="POST",
        )
        try:
            raw = self._post(request, self._timeout)
            payload: Any = json.loads(raw)
        except (OSError, ValueError) as error:
            raise RuntimeError(f"rerank request failed: {error}") from error

        if not isinstance(payload, list):
            raise RuntimeError("rerank response must be a JSON list")
        scores: list[float | None] = [None] * len(texts)
        for item in payload:
            if not isinstance(item, dict):
                raise RuntimeError("rerank response entries must be objects")
            index = item.get("index")
            score = item.get("score")
            if not isinstance(index, int) or isinstance(index, bool):
                raise RuntimeError("rerank response index must be an integer")
            if index < 0 or index >= len(texts):
                raise RuntimeError(f"rerank response index out of range: {index}")
            if scores[index] is not None:
                raise RuntimeError(f"rerank response has duplicate index: {index}")
            if not isinstance(score, (int, float)) or isinstance(score, bool):
                raise RuntimeError(f"rerank response score is not numeric: {score!r}")
            value = float(score)
            if not math.isfinite(value):
                raise RuntimeError("rerank response contains a non-finite score")
            scores[index] = value

        missing = [index for index, score in enumerate(scores) if score is None]
        if missing:
            raise RuntimeError(
                "rerank response is missing indices: "
                + ", ".join(str(index) for index in missing)
            )
        return [float(score) for score in scores if score is not None]
