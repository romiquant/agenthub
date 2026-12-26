"""Reranking: a second-stage scorer applied to fused retrieval candidates.

* :class:`LexicalReranker` - deterministic, offline. Scores query-token
  coverage, saturated term frequency and exact-phrase presence.
* :class:`CrossEncoderReranker` - delegates to an injected callable (e.g. a
  local cross-encoder model the caller owns) or to an external HTTP rerank
  API in the Cohere/Jina response shape. No heavy dependency is added here.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Sequence
from typing import Protocol, runtime_checkable

import httpx

from app.rag.tokenize import tokenize


class RerankError(Exception):
    """Raised when reranking fails. Never carries credentials."""


@runtime_checkable
class Reranker(Protocol):
    def rerank(self, query: str, documents: Sequence[str]) -> list[float]:
        """Return one relevance score per document, aligned with the input."""
        ...


class LexicalReranker:
    """Offline reranker based on query-token coverage and term frequency.

    Score in [0, 1]: ``0.65 * coverage + 0.35 * tf_component`` plus a small
    exact-phrase bonus, where coverage is the fraction of distinct query
    tokens present in the document and tf_component is the mean saturated
    frequency ``tf / (tf + 1)`` of those tokens. A document that mentions
    every query term once outranks one that repeats a single term, which is
    exactly the failure mode of pure BM25/vector ranking this stage fixes.
    """

    def rerank(self, query: str, documents: Sequence[str]) -> list[float]:
        query_tokens = set(tokenize(query))
        if not query_tokens:
            return [0.0] * len(documents)
        phrase = query.strip().lower()
        scores: list[float] = []
        for document in documents:
            counts = Counter(tokenize(document))
            present = query_tokens & counts.keys()
            coverage = len(present) / len(query_tokens)
            tf_component = (
                sum(counts[token] / (counts[token] + 1) for token in present)
                / len(query_tokens)
            )
            score = 0.65 * coverage + 0.35 * tf_component
            if len(phrase) >= 4 and phrase in document.lower():
                score += 0.1
            scores.append(min(score, 1.0))
        return scores


class CrossEncoderReranker:
    """Rerank via an injected callable or an external HTTP rerank API.

    Exactly one of ``scorer`` / ``endpoint`` must be given. The HTTP variant
    POSTs ``{"query", "documents", "model"?}`` and accepts either
    ``{"results": [{"index": i, "score": s}, ...]}`` (Cohere/Jina shape,
    ``relevance_score`` also accepted) or ``{"scores": [...]}``.
    """

    def __init__(
        self,
        scorer: Callable[[str, Sequence[str]], Sequence[float]] | None = None,
        *,
        endpoint: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout_seconds: float = 30.0,
        client: httpx.Client | None = None,
    ):
        if (scorer is None) == (endpoint is None):
            raise ValueError("pass exactly one of scorer or endpoint")
        self._scorer = scorer
        self._endpoint = endpoint
        self._api_key = api_key
        self._model = model
        self._owns_client = client is None and endpoint is not None
        self._client = client
        if endpoint is not None and client is None:
            self._client = httpx.Client(trust_env=False, timeout=timeout_seconds)

    def rerank(self, query: str, documents: Sequence[str]) -> list[float]:
        if not documents:
            return []
        if self._scorer is not None:
            try:
                scores = [float(score) for score in self._scorer(query, documents)]
            except Exception as exc:  # caller-owned model; surface uniformly
                raise RerankError(
                    f"rerank scorer failed ({type(exc).__name__})"
                ) from None
        else:
            scores = self._rerank_http(query, documents)
        if len(scores) != len(documents) or any(math.isnan(s) for s in scores):
            raise RerankError("rerank response did not match the request")
        return scores

    def _rerank_http(self, query: str, documents: Sequence[str]) -> list[float]:
        assert self._client is not None and self._endpoint is not None
        headers = {}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        body: dict[str, object] = {"query": query, "documents": list(documents)}
        if self._model:
            body["model"] = self._model
        try:
            response = self._client.post(self._endpoint, headers=headers, json=body)
        except httpx.HTTPError as exc:
            raise RerankError(f"rerank request failed ({type(exc).__name__})") from None
        if response.status_code != 200:
            raise RerankError(
                f"rerank request failed with status {response.status_code}"
            )
        try:
            payload = response.json()
            if "scores" in payload:
                return [float(score) for score in payload["scores"]]
            scores = [0.0] * len(documents)
            for row in payload["results"]:
                value = row.get("score", row.get("relevance_score"))
                scores[int(row["index"])] = float(value)
            return scores
        except (ValueError, KeyError, TypeError, IndexError):
            raise RerankError("rerank response was malformed") from None

    def close(self) -> None:
        if self._owns_client and self._client is not None:
            self._client.close()
