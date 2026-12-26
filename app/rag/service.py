"""KnowledgeService: ingest, ACL-aware hybrid search, cited extractive answers.

Retrieval pipeline: candidate recall (vector + lexical union from the store)
-> relevance gate (refusal) -> Reciprocal Rank Fusion -> optional rerank.

Refusal uses an *absolute* relevance signal, not the fused rank score: a
rank-based score always has a winner even for a nonsense query. Relevance is
``max(clamped cosine, 0.85 * query-token coverage)`` in hybrid mode, the
cosine alone in vector mode, and coverage alone in lexical mode. Candidates
below the threshold are dropped; if none survive, the search is refused.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from app.auth import Principal
from app.memory.policy import contains_credential_like_content
from app.rag.chunking import ChunkConfig, split_text
from app.rag.embeddings import EmbeddingProvider, HashEmbeddingProvider
from app.rag.rerank import LexicalReranker, Reranker
from app.rag.store import (
    Candidate,
    InMemoryKnowledgeStore,
    KnowledgeChunk,
    KnowledgeStore,
    Visibility,
    make_chunk_id,
)
from app.rag.tokenize import tokenize

SearchMode = Literal["hybrid", "vector", "lexical"]

# Tuned so an unrelated query (cosine ~0, coverage 0) is refused while a
# query sharing its terms with a chunk passes, for both the offline hash
# embedder and real semantic embeddings. Tune per embedding provider.
DEFAULT_REFUSAL_THRESHOLD = 0.18

REFUSAL_ANSWER = "知识库中没有找到足够相关的内容，无法回答该问题。"

_SENTENCE_SPLIT = re.compile(r"[^。！？.!?;；\n]+[。！？.!?;；]?")


class KnowledgeError(Exception):
    """Base class for knowledge-base errors."""


class CredentialContentRejected(KnowledgeError, ValueError):
    """Ingested content looks like it contains a credential."""


class DocumentNotFound(KnowledgeError):
    """Document does not exist for this principal (existence is not leaked)."""


def _coverage(query_tokens: set[str], chunk: KnowledgeChunk) -> float:
    if not query_tokens:
        return 0.0
    present = query_tokens & set(tokenize(f"{chunk.title}\n{chunk.text}"))
    return len(present) / len(query_tokens)


class KnowledgeService:
    def __init__(
        self,
        store: KnowledgeStore | None = None,
        embedding_provider: EmbeddingProvider | None = None,
        *,
        reranker: Reranker | None = None,
        chunk_config: ChunkConfig | None = None,
        refusal_threshold: float = DEFAULT_REFUSAL_THRESHOLD,
        candidate_limit: int = 50,
        rrf_k: int = 60,
    ):
        self._embeddings = embedding_provider or HashEmbeddingProvider()
        self._store = store or InMemoryKnowledgeStore(
            dimensions=self._embeddings.dimensions
        )
        if (
            self._store.dimensions is not None
            and self._store.dimensions != self._embeddings.dimensions
        ):
            raise ValueError(
                f"store dimensions {self._store.dimensions} do not match "
                f"embedding provider dimensions {self._embeddings.dimensions}"
            )
        self._reranker = reranker or LexicalReranker()
        self._chunk_config = chunk_config or ChunkConfig()
        self._refusal_threshold = refusal_threshold
        self._candidate_limit = candidate_limit
        self._rrf_k = rrf_k

    # -- ingest ---------------------------------------------------------

    def ingest(
        self,
        principal: Principal,
        *,
        document_id: str,
        title: str,
        text: str,
        visibility: str = Visibility.PRIVATE.value,
        shared_with: Sequence[str] = (),
        groups: Sequence[str] = (),
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Chunk, embed and store a document, replacing any previous version.

        Re-ingesting the same ``document_id`` as the same owner replaces the
        old chunks atomically. Content that looks like a credential is
        rejected before anything is embedded or stored.
        """
        if not document_id.strip() or not title.strip() or not text.strip():
            raise ValueError("document_id, title and text must not be empty")
        try:
            visibility_enum = Visibility(visibility)
        except ValueError:
            raise ValueError(
                f"visibility must be one of {[v.value for v in Visibility]}"
            ) from None
        metadata_dict = dict(metadata or {})
        probe = "\n".join(
            [title, text, json.dumps(metadata_dict, ensure_ascii=False, default=str)]
        )
        if contains_credential_like_content(probe):
            raise CredentialContentRejected(
                "document appears to contain credential-like content"
            )

        chunk_texts = split_text(text, self._chunk_config)
        if not chunk_texts:
            raise ValueError("document produced no chunks")
        embeddings = self._embeddings.embed(
            [f"{title}\n{chunk_text}" for chunk_text in chunk_texts]
        )
        chunks = [
            KnowledgeChunk(
                chunk_id=make_chunk_id(
                    principal.tenant_id, principal.user_id, document_id, index
                ),
                tenant_id=principal.tenant_id,
                owner_id=principal.user_id,
                document_id=document_id,
                chunk_index=index,
                title=title,
                text=chunk_text,
                visibility=visibility_enum,
                shared_with=tuple(dict.fromkeys(shared_with)),
                allowed_groups=tuple(dict.fromkeys(groups)),
                embedding=tuple(embedding),
                metadata=metadata_dict,
            )
            for index, (chunk_text, embedding) in enumerate(
                zip(chunk_texts, embeddings, strict=True)
            )
        ]
        self._store.upsert_document(chunks)
        return {
            "document_id": document_id,
            "title": title,
            "visibility": visibility_enum.value,
            "chunk_count": len(chunks),
            "chunk_ids": [chunk.chunk_id for chunk in chunks],
        }

    def delete_document(
        self, principal: Principal, document_id: str
    ) -> dict[str, Any]:
        """Delete a document. Only the owner can; others see DocumentNotFound."""
        deleted = self._store.delete_document(
            principal.tenant_id, principal.user_id, document_id
        )
        if deleted == 0:
            raise DocumentNotFound(document_id)
        return {"document_id": document_id, "deleted_chunks": deleted}

    # -- search ---------------------------------------------------------

    def search(
        self,
        principal: Principal,
        query: str,
        *,
        limit: int = 5,
        groups: Sequence[str] = (),
        mode: SearchMode = "hybrid",
        rerank: bool = True,
        min_score: float | None = None,
    ) -> dict[str, Any]:
        """Hybrid search with ACL filtering, RRF fusion and refusal.

        ``min_score`` overrides the refusal threshold: candidates whose
        absolute relevance (see module docstring) falls below it are dropped,
        and if none remain the result is ``refused=True`` with no results.
        The reported ``score`` is the final ranking score (rerank score when
        reranking, normalised RRF for hybrid, cosine for vector, lexical
        coverage-weighted score for lexical), not the relevance gate value.
        """
        if limit < 1:
            raise ValueError("limit must be at least 1")
        if mode not in ("hybrid", "vector", "lexical"):
            raise ValueError("mode must be 'hybrid', 'vector' or 'lexical'")
        threshold = self._refusal_threshold if min_score is None else min_score
        base: dict[str, Any] = {"query": query, "mode": mode, "threshold": threshold}

        query_tokens = set(tokenize(query))
        if not query_tokens:
            return {**base, "refused": True, "results": []}
        query_embedding = (
            None if mode == "lexical" else self._embeddings.embed([query])[0]
        )
        candidates = self._store.search_candidates(
            principal,
            query_text=query,
            query_embedding=query_embedding,
            groups=tuple(groups),
            mode=mode,
            candidate_limit=max(self._candidate_limit, limit),
        )

        scored: list[tuple[Candidate, float]] = []
        for candidate in candidates:
            relevance = self._relevance(candidate, query_tokens, mode)
            if relevance >= threshold:
                scored.append((candidate, relevance))
        if not scored:
            return {**base, "refused": True, "results": []}

        ranked = self._rank(scored, mode)
        if rerank:
            documents = [
                f"{candidate.chunk.title}\n{candidate.chunk.text}"
                for (candidate, _), _ in ranked
            ]
            rerank_scores = self._reranker.rerank(query, documents)
            # Stable sort: fused order breaks rerank-score ties.
            order = sorted(
                range(len(ranked)), key=lambda i: rerank_scores[i], reverse=True
            )
            final = [
                (ranked[i][0][0], ranked[i][0][1], rerank_scores[i]) for i in order
            ]
        else:
            final = [
                (candidate, relevance, score)
                for (candidate, relevance), score in ranked
            ]

        results = [
            {
                "chunk_id": candidate.chunk.chunk_id,
                "document_id": candidate.chunk.document_id,
                "chunk_index": candidate.chunk.chunk_index,
                "title": candidate.chunk.title,
                "text": candidate.chunk.text,
                "score": round(score, 6),
                "relevance": round(relevance, 6),
                "vector_score": (
                    None
                    if candidate.vector_score is None
                    else round(candidate.vector_score, 6)
                ),
                "lexical_score": (
                    None
                    if candidate.lexical_score is None
                    else round(candidate.lexical_score, 6)
                ),
                "citation": candidate.chunk.citation,
                "metadata": candidate.chunk.metadata,
            }
            for candidate, relevance, score in final[:limit]
        ]
        return {**base, "refused": False, "results": results}

    def _relevance(
        self, candidate: Candidate, query_tokens: set[str], mode: SearchMode
    ) -> float:
        cosine = max(0.0, candidate.vector_score or 0.0)
        coverage = _coverage(query_tokens, candidate.chunk)
        if mode == "vector":
            return cosine
        if mode == "lexical":
            return coverage
        return max(cosine, 0.85 * coverage)

    def _rank(
        self, scored: list[tuple[Candidate, float]], mode: SearchMode
    ) -> list[tuple[tuple[Candidate, float], float]]:
        """Order candidates and attach the ranking score for the mode."""
        if mode == "vector":
            ordered = sorted(
                scored, key=lambda item: item[0].vector_score or 0.0, reverse=True
            )
            return [
                (item, max(0.0, item[0].vector_score or 0.0)) for item in ordered
            ]
        if mode == "lexical":
            ordered = sorted(
                scored, key=lambda item: item[0].lexical_score or 0.0, reverse=True
            )
            return [(item, item[1]) for item in ordered]

        # Reciprocal Rank Fusion over the two rankings. Only candidates that
        # passed the relevance gate participate, so ranks are computed within
        # the surviving set.
        def ranks(key: Any) -> dict[str, int]:
            ordered = sorted(
                (item for item in scored if key(item[0]) is not None),
                key=lambda item: key(item[0]),
                reverse=True,
            )
            return {
                item[0].chunk.chunk_id: rank + 1 for rank, item in enumerate(ordered)
            }

        vector_ranks = ranks(lambda c: c.vector_score)
        lexical_ranks = ranks(
            lambda c: c.lexical_score if (c.lexical_score or 0.0) > 0 else None
        )
        max_rrf = 2.0 / (self._rrf_k + 1)
        fused: list[tuple[tuple[Candidate, float], float]] = []
        for item in scored:
            chunk_id = item[0].chunk.chunk_id
            rrf = 0.0
            if chunk_id in vector_ranks:
                rrf += 1.0 / (self._rrf_k + vector_ranks[chunk_id])
            if chunk_id in lexical_ranks:
                rrf += 1.0 / (self._rrf_k + lexical_ranks[chunk_id])
            fused.append((item, rrf / max_rrf))
        # Tie-break on absolute relevance, then chunk_id for determinism.
        fused.sort(key=lambda pair: (pair[1], pair[0][1]), reverse=True)
        return fused

    # -- answer ---------------------------------------------------------

    def answer(
        self,
        principal: Principal,
        query: str,
        *,
        limit: int = 3,
        groups: Sequence[str] = (),
        mode: SearchMode = "hybrid",
        rerank: bool = True,
        min_score: float | None = None,
    ) -> dict[str, Any]:
        """Extractive answer: best-matching sentences with citation markers.

        No LLM is called. When search refuses, the answer is an explicit
        refusal rather than a fabricated response.
        """
        outcome = self.search(
            principal,
            query,
            limit=limit,
            groups=groups,
            mode=mode,
            rerank=rerank,
            min_score=min_score,
        )
        if outcome["refused"]:
            return {
                "answer": REFUSAL_ANSWER,
                "refused": True,
                "citations": [],
                "results": [],
            }
        query_tokens = set(tokenize(query))
        lines: list[str] = []
        citations: list[str] = []
        for result in outcome["results"]:
            excerpt = self._best_sentences(result["text"], query_tokens)
            lines.append(f"{excerpt} {result['citation']}")
            citations.append(result["citation"])
        return {
            "answer": "\n".join(lines),
            "refused": False,
            "citations": citations,
            "results": outcome["results"],
        }

    @staticmethod
    def _best_sentences(text: str, query_tokens: set[str], max_sentences: int = 2) -> str:
        sentences = [s.strip() for s in _SENTENCE_SPLIT.findall(text) if s.strip()]
        if not sentences:
            return text.strip()
        ranked = sorted(
            enumerate(sentences),
            key=lambda pair: len(query_tokens & set(tokenize(pair[1]))),
            reverse=True,
        )
        chosen = sorted(index for index, _ in ranked[:max_sentences])
        return " ".join(sentences[index] for index in chosen)
