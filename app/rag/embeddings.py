"""Embedding providers.

Two implementations behind one small protocol:

* :class:`HashEmbeddingProvider` - deterministic, fully offline token-hashing
  embeddings. The same text always yields the same vector, and texts that
  share tokens land close together. It has no semantic generalisation beyond
  token overlap (synonyms do not match), which makes it suitable for tests,
  local development and air-gapped demos, not as a production semantic model.
* :class:`OpenAIEmbeddingProvider` - calls an OpenAI-compatible
  ``/v1/embeddings`` endpoint with httpx. The API key is only ever sent in the
  Authorization header and is never included in error messages.
"""

from __future__ import annotations

import hashlib
import math
import struct
from collections import Counter
from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import httpx

from app.rag.tokenize import tokenize

if TYPE_CHECKING:
    from app.config import Settings


class EmbeddingError(Exception):
    """Raised when embeddings cannot be produced. Never carries credentials."""


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Anything that can embed a batch of texts into fixed-width vectors."""

    @property
    def dimensions(self) -> int:
        """Width of every vector returned by :meth:`embed`."""
        ...

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one L2-normalised vector per input text, in order."""
        ...


def l2_normalize(vector: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        return [0.0] * len(vector)
    return [value / norm for value in vector]


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError("vectors must have the same dimensions")
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / (left_norm * right_norm)


class HashEmbeddingProvider:
    """Deterministic offline embeddings via hashed random projection.

    Each token (plus adjacent-token bigrams at half weight) is hashed with
    SHAKE-128 into a deterministic pseudo-random dense vector, weighted by
    ``1 + ln(tf)``, summed and L2-normalised. Distinct tokens are therefore
    near-orthogonal (cosine noise ~1/sqrt(dimensions)) while shared tokens
    pull texts together in proportion to their overlap. A dense projection
    is used instead of single-bucket feature hashing because one bucket
    collision between two heavy tokens would otherwise create a large
    spurious similarity.
    """

    def __init__(self, dimensions: int = 384):
        if dimensions < 8:
            raise ValueError("dimensions must be at least 8")
        self._dimensions = dimensions

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        tokens = tokenize(text)
        features: Counter[str] = Counter(tokens)
        for first, second in zip(tokens, tokens[1:], strict=False):
            features[f"{first} {second}"] += 0.5
        vector = [0.0] * self._dimensions
        for feature, count in features.items():
            raw = hashlib.shake_128(feature.encode("utf-8")).digest(
                self._dimensions * 2
            )
            weight = 1.0 + math.log(count)
            for index, value in enumerate(
                struct.unpack(f"<{self._dimensions}H", raw)
            ):
                vector[index] += weight * (value / 32767.5 - 1.0)
        return l2_normalize(vector)


class OpenAIEmbeddingProvider:
    """Embeddings from an OpenAI-compatible ``/v1/embeddings`` endpoint.

    ``dimensions`` is sent in the request body, which the
    ``text-embedding-3-*`` family supports; models that do not accept the
    parameter will reject the request, so pair this provider with such a
    model (the default) or an endpoint that ignores unknown fields.
    """

    def __init__(
        self,
        api_key: str,
        *,
        model: str = "text-embedding-3-small",
        dimensions: int = 1536,
        base_url: str = "https://api.openai.com",
        timeout_seconds: float = 30.0,
        client: httpx.Client | None = None,
    ):
        if not api_key:
            raise EmbeddingError("an API key is required for OpenAI embeddings")
        if dimensions < 1:
            raise ValueError("dimensions must be positive")
        self._api_key = api_key
        self._model = model
        self._dimensions = dimensions
        self._base_url = base_url.rstrip("/")
        self._owns_client = client is None
        # trust_env=False: proxy/CA environment variables must not silently
        # reroute requests that carry the API key.
        self._client = client or httpx.Client(trust_env=False, timeout=timeout_seconds)

    @classmethod
    def from_settings(cls, settings: Settings) -> OpenAIEmbeddingProvider:
        return cls(
            settings.openai_api_key,
            model=settings.embedding_model,
            dimensions=settings.embedding_dims,
        )

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @property
    def model(self) -> str:
        return self._model

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            response = self._client.post(
                f"{self._base_url}/v1/embeddings",
                headers={"Authorization": f"Bearer {self._api_key}"},
                json={
                    "model": self._model,
                    "input": list(texts),
                    "dimensions": self._dimensions,
                },
            )
        except httpx.HTTPError as exc:
            # Deliberately drop the original message: transport errors can
            # embed request details, and errors must never leak the key.
            raise EmbeddingError(
                f"embedding request failed ({type(exc).__name__})"
            ) from None
        if response.status_code != 200:
            raise EmbeddingError(
                f"embedding request failed with status {response.status_code}"
            )
        try:
            payload = response.json()
            rows = sorted(payload["data"], key=lambda row: row["index"])
            vectors = [[float(value) for value in row["embedding"]] for row in rows]
        except (ValueError, KeyError, TypeError, IndexError):
            raise EmbeddingError("embedding response was malformed") from None
        if len(vectors) != len(texts):
            raise EmbeddingError("embedding response count did not match the request")
        if any(len(vector) != self._dimensions for vector in vectors):
            raise EmbeddingError("embedding response had unexpected dimensions")
        return [l2_normalize(vector) for vector in vectors]

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> OpenAIEmbeddingProvider:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
