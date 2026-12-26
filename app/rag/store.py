"""Knowledge chunk storage: in-memory and PostgreSQL/pgvector backends.

Both backends expose the same contract and the same ACL semantics:

* a chunk is only ever visible inside its own tenant;
* the owner always sees their own chunks;
* ``visibility="tenant"`` shares with every user in the tenant;
* ``visibility="shared"`` shares with the users in ``shared_with``;
* ``allowed_groups`` is an additional grant: a search that presents one of
  those groups (``groups=...``) can see the chunk regardless of visibility.

Candidate recall returns the union of the best vector matches and the best
lexical matches, each with its raw score; fusion, refusal and reranking live
in :mod:`app.rag.service`. Lexical scoring is BM25 in memory and
``ts_rank`` over a pre-tokenized tsvector in PostgreSQL, so raw lexical
scores are not comparable across backends - only their ranking is used.
"""

from __future__ import annotations

import hashlib
import math
import threading
from collections import Counter
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from app.auth import Principal
from app.rag.embeddings import cosine_similarity
from app.rag.tokenize import tokenize

if TYPE_CHECKING:
    from app.config import Settings


class Visibility(StrEnum):
    PRIVATE = "private"
    TENANT = "tenant"
    SHARED = "shared"


def make_chunk_id(tenant_id: str, owner_id: str, document_id: str, chunk_index: int) -> str:
    parts = [tenant_id, owner_id, document_id, str(chunk_index)]
    payload = b"".join(len(p.encode()).to_bytes(4, "big") + p.encode() for p in parts)
    return "chk_" + hashlib.sha256(payload).hexdigest()[:32]


@dataclass(frozen=True)
class KnowledgeChunk:
    chunk_id: str
    tenant_id: str
    owner_id: str
    document_id: str
    chunk_index: int
    title: str
    text: str
    visibility: Visibility
    shared_with: tuple[str, ...] = ()
    allowed_groups: tuple[str, ...] = ()
    embedding: tuple[float, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def citation(self) -> str:
        return f"[{self.document_id}#{self.chunk_index}]"


@dataclass(frozen=True)
class Candidate:
    chunk: KnowledgeChunk
    vector_score: float | None = None
    lexical_score: float | None = None


def is_visible(chunk: KnowledgeChunk, principal: Principal, groups: Sequence[str]) -> bool:
    """ACL predicate. Cross-tenant chunks are never visible."""
    if chunk.tenant_id != principal.tenant_id:
        return False
    if chunk.owner_id == principal.user_id:
        return True
    if chunk.visibility is Visibility.TENANT:
        return True
    if chunk.visibility is Visibility.SHARED and principal.user_id in chunk.shared_with:
        return True
    return bool(set(groups) & set(chunk.allowed_groups))


def bm25_scores(
    query_tokens: Sequence[str],
    documents_tokens: Sequence[Sequence[str]],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    """Okapi BM25 with the non-negative Robertson IDF variant.

    IDF is computed over exactly the documents passed in; callers pass only
    ACL-visible chunks so term statistics never leak across the ACL boundary.
    """
    if not documents_tokens:
        return []
    doc_count = len(documents_tokens)
    avg_length = sum(len(doc) for doc in documents_tokens) / doc_count or 1.0
    doc_freq: Counter[str] = Counter()
    for doc in documents_tokens:
        doc_freq.update(set(doc))
    idf = {
        term: math.log(1.0 + (doc_count - freq + 0.5) / (freq + 0.5))
        for term, freq in doc_freq.items()
    }
    query_terms = set(query_tokens)
    scores: list[float] = []
    for doc in documents_tokens:
        counts = Counter(doc)
        length_norm = 1.0 - b + b * (len(doc) / avg_length)
        score = 0.0
        for term in query_terms:
            freq = counts.get(term, 0)
            if freq:
                score += idf[term] * (freq * (k1 + 1.0)) / (freq + k1 * length_norm)
        scores.append(score)
    return scores


@runtime_checkable
class KnowledgeStore(Protocol):
    @property
    def dimensions(self) -> int | None:
        """Required embedding width, or None if the store adapts to first write."""
        ...

    def upsert_document(self, chunks: Sequence[KnowledgeChunk]) -> None:
        """Replace all chunks of the chunks' (tenant, owner, document)."""
        ...

    def delete_document(self, tenant_id: str, owner_id: str, document_id: str) -> int:
        """Delete one owner's document; return the number of chunks removed."""
        ...

    def search_candidates(
        self,
        principal: Principal,
        *,
        query_text: str,
        query_embedding: Sequence[float] | None,
        groups: Sequence[str],
        mode: str,
        candidate_limit: int,
    ) -> list[Candidate]:
        """Union of top vector and top lexical ACL-visible candidates."""
        ...


class InMemoryKnowledgeStore:
    """Process-local store. Suitable for tests and single-process demos."""

    def __init__(self, dimensions: int | None = None):
        self._dimensions = dimensions
        self._documents: dict[tuple[str, str, str], list[KnowledgeChunk]] = {}
        self._lock = threading.RLock()

    @property
    def dimensions(self) -> int | None:
        return self._dimensions

    def _check_dimensions(self, chunks: Sequence[KnowledgeChunk]) -> None:
        for chunk in chunks:
            if self._dimensions is None:
                self._dimensions = len(chunk.embedding)
            elif len(chunk.embedding) != self._dimensions:
                raise ValueError(
                    f"embedding dimensions {len(chunk.embedding)} do not match "
                    f"store dimensions {self._dimensions}"
                )

    def upsert_document(self, chunks: Sequence[KnowledgeChunk]) -> None:
        if not chunks:
            raise ValueError("upsert_document requires at least one chunk")
        first = chunks[0]
        key = (first.tenant_id, first.owner_id, first.document_id)
        if any(
            (c.tenant_id, c.owner_id, c.document_id) != key for c in chunks
        ):
            raise ValueError("all chunks must belong to the same document")
        with self._lock:
            self._check_dimensions(chunks)
            self._documents[key] = list(chunks)

    def delete_document(self, tenant_id: str, owner_id: str, document_id: str) -> int:
        with self._lock:
            removed = self._documents.pop((tenant_id, owner_id, document_id), [])
            return len(removed)

    def visible_chunks(
        self, principal: Principal, groups: Sequence[str] = ()
    ) -> list[KnowledgeChunk]:
        with self._lock:
            chunks = [c for docs in self._documents.values() for c in docs]
        return [c for c in chunks if is_visible(c, principal, groups)]

    def search_candidates(
        self,
        principal: Principal,
        *,
        query_text: str,
        query_embedding: Sequence[float] | None,
        groups: Sequence[str],
        mode: str,
        candidate_limit: int,
    ) -> list[Candidate]:
        visible = self.visible_chunks(principal, groups)
        if not visible:
            return []

        vector_scores: dict[str, float] = {}
        if mode != "lexical" and query_embedding is not None:
            for chunk in visible:
                vector_scores[chunk.chunk_id] = cosine_similarity(
                    query_embedding, chunk.embedding
                )
        lexical_scores: dict[str, float] = {}
        if mode != "vector":
            docs_tokens = [tokenize(f"{c.title}\n{c.text}") for c in visible]
            for chunk, score in zip(
                visible, bm25_scores(tokenize(query_text), docs_tokens), strict=True
            ):
                if score > 0.0:
                    lexical_scores[chunk.chunk_id] = score

        keep: set[str] = set()
        keep.update(
            chunk_id
            for chunk_id, _ in sorted(
                vector_scores.items(), key=lambda item: item[1], reverse=True
            )[:candidate_limit]
        )
        keep.update(
            chunk_id
            for chunk_id, _ in sorted(
                lexical_scores.items(), key=lambda item: item[1], reverse=True
            )[:candidate_limit]
        )
        return [
            Candidate(
                chunk=chunk,
                vector_score=vector_scores.get(chunk.chunk_id),
                lexical_score=lexical_scores.get(chunk.chunk_id),
            )
            for chunk in visible
            if chunk.chunk_id in keep
        ]


def _vector_literal(embedding: Sequence[float]) -> str:
    return "[" + ",".join(repr(float(value)) for value in embedding) + "]"


def _parse_vector(value: Any) -> tuple[float, ...]:
    if isinstance(value, (list, tuple)):
        return tuple(float(item) for item in value)
    text = str(value).strip().strip("[]")
    if not text:
        return ()
    return tuple(float(item) for item in text.split(","))


# ACL clause shared by candidate recall; parameters, in order:
# tenant_id, owner user_id, user_id (shared_with), groups (text[]).
_ACL_WHERE = """
    tenant_id = %s
    AND (
        owner_id = %s
        OR visibility = 'tenant'
        OR (visibility = 'shared' AND %s = ANY(shared_with))
        OR (allowed_groups && %s::text[])
    )
"""


class PostgresKnowledgeStore:
    """PostgreSQL + pgvector store backed by ``knowledge_chunks``.

    Schema: ``migrations/007_knowledge_base.sql`` (embedding ``vector(1536)``
    by default). ``dimensions`` must match the column width and the embedding
    provider; with the offline hash provider that means constructing it with
    ``dimensions=1536`` too, or altering the column. The lexical side stores
    our own tokenized text (CJK unigrams/bigrams included) in a tsvector, so
    Chinese lexical search works without a segmentation extension.

    Connections come from ``connection_factory`` if given (e.g. a pool's
    ``connection`` method), else a fresh psycopg connection per operation
    from ``dsn`` or ``settings``. psycopg is imported lazily so importing
    this module never requires the driver.
    """

    def __init__(
        self,
        dsn: str | None = None,
        *,
        settings: Settings | None = None,
        dimensions: int = 1536,
        connection_factory: Callable[[], AbstractContextManager[Any]] | None = None,
    ):
        if dsn is None and settings is None and connection_factory is None:
            raise ValueError("pass dsn, settings, or connection_factory")
        self._dsn = dsn
        self._settings = settings
        self._dimensions = dimensions
        self._connection_factory = connection_factory

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def _connect(self) -> AbstractContextManager[Any]:
        if self._connection_factory is not None:
            return self._connection_factory()
        import psycopg
        from psycopg.rows import dict_row

        if self._dsn is not None:
            return psycopg.connect(self._dsn, row_factory=dict_row)
        settings = self._settings
        assert settings is not None
        return psycopg.connect(
            host=settings.postgres_host,
            port=settings.postgres_port,
            dbname=settings.postgres_db,
            user=settings.postgres_user,
            password=settings.postgres_password,
            row_factory=dict_row,
        )

    def _check_dimensions(self, chunks: Sequence[KnowledgeChunk]) -> None:
        for chunk in chunks:
            if len(chunk.embedding) != self._dimensions:
                raise ValueError(
                    f"embedding dimensions {len(chunk.embedding)} do not match "
                    f"store dimensions {self._dimensions}"
                )

    def upsert_document(self, chunks: Sequence[KnowledgeChunk]) -> None:
        if not chunks:
            raise ValueError("upsert_document requires at least one chunk")
        self._check_dimensions(chunks)
        from psycopg.types.json import Jsonb

        first = chunks[0]
        with self._connect() as conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    "DELETE FROM knowledge_chunks "
                    "WHERE tenant_id = %s AND owner_id = %s AND document_id = %s",
                    (first.tenant_id, first.owner_id, first.document_id),
                )
                cursor.executemany(
                    """
                    INSERT INTO knowledge_chunks (
                        chunk_id, tenant_id, owner_id, document_id, chunk_index,
                        title, text, tokenized_text, visibility,
                        shared_with, allowed_groups, metadata, embedding
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector
                    )
                    """,
                    [
                        (
                            chunk.chunk_id,
                            chunk.tenant_id,
                            chunk.owner_id,
                            chunk.document_id,
                            chunk.chunk_index,
                            chunk.title,
                            chunk.text,
                            " ".join(tokenize(f"{chunk.title}\n{chunk.text}")),
                            chunk.visibility.value,
                            list(chunk.shared_with),
                            list(chunk.allowed_groups),
                            Jsonb(chunk.metadata),
                            _vector_literal(chunk.embedding),
                        )
                        for chunk in chunks
                    ],
                )
            conn.commit()

    def delete_document(self, tenant_id: str, owner_id: str, document_id: str) -> int:
        with self._connect() as conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    "DELETE FROM knowledge_chunks "
                    "WHERE tenant_id = %s AND owner_id = %s AND document_id = %s",
                    (tenant_id, owner_id, document_id),
                )
                deleted = cursor.rowcount
            conn.commit()
        return int(deleted)

    def search_candidates(
        self,
        principal: Principal,
        *,
        query_text: str,
        query_embedding: Sequence[float] | None,
        groups: Sequence[str],
        mode: str,
        candidate_limit: int,
    ) -> list[Candidate]:
        query_tokens = sorted(set(tokenize(query_text)))
        use_vector = mode != "lexical" and query_embedding is not None
        use_lexical = mode != "vector" and bool(query_tokens)
        if not use_vector and not use_lexical:
            return []

        acl_params: list[Any] = [
            principal.tenant_id,
            principal.user_id,
            principal.user_id,
            list(groups),
        ]
        ctes = [f"visible AS (SELECT * FROM knowledge_chunks WHERE {_ACL_WHERE})"]
        params: list[Any] = list(acl_params)
        joins: list[str] = []
        conditions: list[str] = []

        if use_vector:
            assert query_embedding is not None
            literal = _vector_literal(query_embedding)
            ctes.append(
                "vector_hits AS ("
                " SELECT chunk_id, 1 - (embedding <=> %s::vector) AS vector_score"
                " FROM visible ORDER BY embedding <=> %s::vector LIMIT %s)"
            )
            params.extend([literal, literal, candidate_limit])
            joins.append("LEFT JOIN vector_hits USING (chunk_id)")
            conditions.append("vector_hits.chunk_id IS NOT NULL")
        if use_lexical:
            # Tokens contain only alphanumerics / Han characters, so joining
            # them into a tsquery string is safe; it still goes as a parameter.
            tsquery = " | ".join(query_tokens)
            ctes.append(
                "lexical_hits AS ("
                " SELECT chunk_id,"
                " ts_rank(search_tsv, to_tsquery('simple', %s)) AS lexical_score"
                " FROM visible"
                " WHERE search_tsv @@ to_tsquery('simple', %s)"
                " ORDER BY lexical_score DESC LIMIT %s)"
            )
            params.extend([tsquery, tsquery, candidate_limit])
            joins.append("LEFT JOIN lexical_hits USING (chunk_id)")
            conditions.append("lexical_hits.chunk_id IS NOT NULL")

        vector_expr = "vector_hits.vector_score" if use_vector else "NULL"
        lexical_expr = "lexical_hits.lexical_score" if use_lexical else "NULL"
        sql = (
            f"WITH {', '.join(ctes)} "
            f"SELECT visible.*, {vector_expr} AS vector_score, "
            f"{lexical_expr} AS lexical_score "
            f"FROM visible {' '.join(joins)} "
            f"WHERE {' OR '.join(conditions)}"
        )
        with self._connect() as conn:
            with conn.cursor() as cursor:
                cursor.execute(sql, params)
                rows = cursor.fetchall()
        return [self._candidate_from_row(row) for row in rows]

    @staticmethod
    def _candidate_from_row(row: dict[str, Any]) -> Candidate:
        chunk = KnowledgeChunk(
            chunk_id=row["chunk_id"],
            tenant_id=row["tenant_id"],
            owner_id=row["owner_id"],
            document_id=row["document_id"],
            chunk_index=int(row["chunk_index"]),
            title=row["title"],
            text=row["text"],
            visibility=Visibility(row["visibility"]),
            shared_with=tuple(row.get("shared_with") or ()),
            allowed_groups=tuple(row.get("allowed_groups") or ()),
            embedding=_parse_vector(row.get("embedding") or ()),
            metadata=dict(row.get("metadata") or {}),
        )
        vector_score = row.get("vector_score")
        lexical_score = row.get("lexical_score")
        return Candidate(
            chunk=chunk,
            vector_score=None if vector_score is None else float(vector_score),
            lexical_score=None if lexical_score is None else float(lexical_score),
        )
