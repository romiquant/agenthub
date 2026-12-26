"""Tests for the hybrid-retrieval RAG module (app/rag).

Everything runs offline: hash embeddings, in-memory store, httpx
MockTransport for the HTTP providers, and a fake connection for the
PostgreSQL store's SQL generation (no live PostgreSQL is required).
"""

import math
import re
from contextlib import contextmanager
from pathlib import Path

import httpx
import pytest

from app.auth import Principal
from app.rag import (
    ChunkConfig,
    CredentialContentRejected,
    CrossEncoderReranker,
    DocumentNotFound,
    EmbeddingError,
    HashEmbeddingProvider,
    InMemoryKnowledgeStore,
    KnowledgeService,
    LexicalReranker,
    OpenAIEmbeddingProvider,
    PostgresKnowledgeStore,
    RerankError,
    cosine_similarity,
    split_text,
    tokenize,
)

ALICE = Principal(tenant_id="tenant-1", user_id="alice")
BOB = Principal(tenant_id="tenant-1", user_id="bob")
CAROL = Principal(tenant_id="tenant-1", user_id="carol")
EVE = Principal(tenant_id="tenant-2", user_id="eve")


def make_service(**kwargs) -> KnowledgeService:
    return KnowledgeService(**kwargs)


def doc_ids(outcome: dict) -> list[str]:
    return [result["document_id"] for result in outcome["results"]]


# -- tokenization -------------------------------------------------------


def test_tokenize_english_and_chinese():
    tokens = tokenize("Annual leave policy 报销政策")
    assert "annual" in tokens
    assert "leave" in tokens
    # CJK unigrams and bigrams are both emitted.
    assert "报" in tokens
    assert "报销" in tokens
    assert "政策" in tokens


def test_tokenize_drops_stopwords_and_breaks_bigrams():
    tokens = tokenize("the policy of the company 公司的政策")
    assert "the" not in tokens
    assert "of" not in tokens
    assert "公司" in tokens
    assert "政策" in tokens
    assert "司的" not in tokens
    assert "的政" not in tokens


# -- embeddings ---------------------------------------------------------


def test_hash_embedding_is_deterministic_and_normalized():
    provider = HashEmbeddingProvider(dimensions=128)
    first, second = provider.embed(["报销政策 annual leave"] * 2)
    assert first == second
    assert len(first) == 128
    assert math.isclose(math.sqrt(sum(v * v for v in first)), 1.0, abs_tol=1e-9)
    # A fresh provider instance produces identical vectors (no random seed).
    assert HashEmbeddingProvider(dimensions=128).embed(["报销政策 annual leave"]) == [
        first
    ]


def test_hash_embedding_similarity_follows_token_overlap():
    provider = HashEmbeddingProvider()
    base, related, unrelated = provider.embed(
        [
            "annual leave policy for employees",
            "annual leave days and policy",
            "quantum chromodynamics lattice gauge theory",
        ]
    )
    assert cosine_similarity(base, related) > 0.3
    assert abs(cosine_similarity(base, unrelated)) < 0.1


def test_hash_embedding_empty_text_is_zero_vector():
    (vector,) = HashEmbeddingProvider(dimensions=32).embed(["the and of"])
    assert vector == [0.0] * 32


def test_openai_embedding_provider_parses_and_sorts_response():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["auth_scheme"] = request.headers["Authorization"].split()[0]
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [0.0, 3.0, 4.0]},
                    {"index": 0, "embedding": [1.0, 0.0, 0.0]},
                ]
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler), trust_env=False)
    provider = OpenAIEmbeddingProvider(
        "test-key-value", model="text-embedding-3-small", dimensions=3, client=client
    )
    vectors = provider.embed(["first", "second"])
    assert seen == {"path": "/v1/embeddings", "auth_scheme": "Bearer"}
    assert vectors[0] == [1.0, 0.0, 0.0]
    assert vectors[1] == pytest.approx([0.0, 0.6, 0.8])  # L2-normalised
    assert provider.embed([]) == []


def test_openai_embedding_provider_error_does_not_leak_key():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "bad key test-key-value"}})

    client = httpx.Client(transport=httpx.MockTransport(handler), trust_env=False)
    provider = OpenAIEmbeddingProvider("test-key-value", dimensions=3, client=client)
    with pytest.raises(EmbeddingError) as excinfo:
        provider.embed(["hello"])
    assert "401" in str(excinfo.value)
    assert "test-key-value" not in str(excinfo.value)


def test_openai_embedding_provider_uses_trust_env_false():
    provider = OpenAIEmbeddingProvider("test-key-value", dimensions=3)
    try:
        assert provider._client._trust_env is False
    finally:
        provider.close()


# -- chunking -----------------------------------------------------------


def test_chunking_packs_paragraphs_with_overlap():
    text = "\n\n".join(
        f"Paragraph {i} " + " ".join(f"word{j}" for j in range(20)) for i in range(6)
    )
    chunks = split_text(text, ChunkConfig(max_chars=200, overlap_chars=40))
    assert len(chunks) > 1
    assert all(len(chunk) <= 200 for chunk in chunks)
    # Each subsequent chunk starts with the tail of the previous one.
    for previous, current in zip(chunks, chunks[1:], strict=False):
        assert current.split("\n\n")[0] in previous


def test_chunking_hard_splits_long_sentence_with_overlap():
    text = "这是一个很长的句子没有标点" * 100
    chunks = split_text(text, ChunkConfig(max_chars=200, overlap_chars=40))
    assert len(chunks) > 1
    assert all(len(chunk) <= 200 for chunk in chunks)
    assert chunks[0][-40:] == chunks[1][:40]


def test_chunking_empty_and_short_text():
    assert split_text("   \n\n  ") == []
    assert split_text("hello world") == ["hello world"]
    with pytest.raises(ValueError):
        ChunkConfig(max_chars=100, overlap_chars=100)


# -- ingest / delete ----------------------------------------------------


def test_ingest_and_search_roundtrip_with_citation():
    service = make_service()
    outcome = service.ingest(
        ALICE,
        document_id="policy",
        title="报销政策",
        text="员工报销需要在三十天内提交发票。差旅报销包含机票和酒店费用。",
        visibility="tenant",
    )
    assert outcome["chunk_count"] == 1
    result = service.search(BOB, "报销发票怎么提交")
    assert result["refused"] is False
    (hit,) = result["results"]
    assert hit["document_id"] == "policy"
    assert hit["title"] == "报销政策"
    assert re.fullmatch(r"\[policy#\d+\]", hit["citation"])
    assert hit["chunk_id"]
    assert 0.0 < hit["score"] <= 1.0


def test_reingest_replaces_old_chunks():
    service = make_service()
    service.ingest(
        ALICE, document_id="doc", title="Fruit", text="apples and oranges are fruit"
    )
    service.ingest(
        ALICE, document_id="doc", title="Fruit", text="bananas and grapes are fruit"
    )
    assert service.search(ALICE, "apples oranges")["refused"] is True
    assert doc_ids(service.search(ALICE, "bananas grapes")) == ["doc"]


def test_ingest_rejects_credential_like_content():
    service = make_service()
    with pytest.raises(CredentialContentRejected):
        service.ingest(
            ALICE,
            document_id="secret",
            title="Keys",
            text="the deploy key is sk-" + "a" * 32,
        )
    # Nothing was stored.
    assert service.search(ALICE, "deploy key")["refused"] is True


def test_delete_document_only_owner():
    service = make_service()
    service.ingest(
        ALICE,
        document_id="shared-doc",
        title="Guide",
        text="kubernetes deployment guide",
        visibility="tenant",
    )
    with pytest.raises(DocumentNotFound):
        service.delete_document(BOB, "shared-doc")
    # Still there after the non-owner attempt.
    assert doc_ids(service.search(BOB, "kubernetes deployment")) == ["shared-doc"]
    assert service.delete_document(ALICE, "shared-doc")["deleted_chunks"] == 1
    assert service.search(ALICE, "kubernetes deployment")["refused"] is True
    with pytest.raises(DocumentNotFound):
        service.delete_document(ALICE, "shared-doc")


# -- ACL ----------------------------------------------------------------


def test_acl_private_tenant_shared_and_cross_tenant():
    service = make_service()
    service.ingest(
        ALICE, document_id="private", title="P", text="xylophone private notes"
    )
    service.ingest(
        ALICE,
        document_id="tenant",
        title="T",
        text="xylophone tenant handbook",
        visibility="tenant",
    )
    service.ingest(
        ALICE,
        document_id="shared",
        title="S",
        text="xylophone shared memo",
        visibility="shared",
        shared_with=["bob"],
    )

    assert set(doc_ids(service.search(ALICE, "xylophone", limit=10))) == {
        "private",
        "tenant",
        "shared",
    }
    # Bob: tenant + explicitly shared, but not Alice's private document.
    assert set(doc_ids(service.search(BOB, "xylophone", limit=10))) == {
        "tenant",
        "shared",
    }
    # Carol: tenant only.
    assert set(doc_ids(service.search(CAROL, "xylophone", limit=10))) == {"tenant"}
    # Eve is in another tenant: nothing is visible, not even tenant/shared.
    eve_result = service.search(EVE, "xylophone", limit=10)
    assert eve_result["refused"] is True
    assert eve_result["results"] == []


def test_acl_group_grant():
    service = make_service()
    service.ingest(
        ALICE,
        document_id="eng-doc",
        title="Runbook",
        text="zephyr incident runbook for engineers",
        visibility="private",
        groups=["engineering"],
    )
    assert service.search(BOB, "zephyr incident")["refused"] is True
    assert doc_ids(service.search(BOB, "zephyr incident", groups=["engineering"])) == [
        "eng-doc"
    ]
    assert service.search(BOB, "zephyr incident", groups=["sales"])["refused"] is True
    # Groups never cross the tenant boundary.
    assert (
        service.search(EVE, "zephyr incident", groups=["engineering"])["refused"]
        is True
    )


# -- hybrid retrieval, fusion, rerank -----------------------------------


class StubEmbeddingProvider:
    """Fixed vectors keyed by markers, to control vector ranking exactly."""

    dimensions = 2

    def embed(self, texts):
        vectors = []
        for text in texts:
            if "markera" in text:
                vectors.append([1.0, 0.0])
            elif "markerb" in text:
                vectors.append([0.8, 0.6])
            elif "markerc" in text:
                vectors.append([0.0, 1.0])
            else:  # the query
                vectors.append([1.0, 0.0])
        return vectors


def test_hybrid_rrf_ranking_differs_from_pure_vector():
    service = KnowledgeService(
        InMemoryKnowledgeStore(dimensions=2), StubEmbeddingProvider()
    )
    # A: perfect vector match, weak lexical match (one query term).
    service.ingest(ALICE, document_id="a", title="ta", text="markera delta")
    # B: slightly worse vector, best lexical (all query terms, repeated).
    service.ingest(
        ALICE,
        document_id="b",
        title="tb",
        text="markerb alpha beta gamma delta alpha beta gamma delta",
    )
    # C: no vector match, mid lexical; pushes A down the lexical ranking.
    service.ingest(ALICE, document_id="c", title="tc", text="markerc alpha beta gamma")

    query = "alpha beta gamma delta"
    vector = service.search(ALICE, query, mode="vector", rerank=False)
    lexical = service.search(ALICE, query, mode="lexical", rerank=False)
    hybrid = service.search(ALICE, query, mode="hybrid", rerank=False)

    assert doc_ids(vector)[0] == "a"
    assert doc_ids(lexical)[0] == "b"
    # RRF: B is 2nd vector + 1st lexical, A is 1st vector + 3rd lexical,
    # so the fused ranking puts B first even though pure vector prefers A.
    assert doc_ids(hybrid)[0] == "b"
    assert doc_ids(hybrid) != doc_ids(vector)


def test_rerank_changes_ordering():
    service = make_service()
    # A repeats one rare query term: BM25 and hash-vector both rank it first.
    service.ingest(ALICE, document_id="a", title="x1", text=" ".join(["delta"] * 6))
    # B covers every query term but is diluted by filler.
    service.ingest(
        ALICE,
        document_id="b",
        title="x2",
        text="alpha beta gamma delta " + " ".join(f"filler{i}" for i in range(60)),
    )
    # Fillers make alpha/beta/gamma common, so their IDF is low.
    for i in range(5):
        service.ingest(
            ALICE,
            document_id=f"f{i}",
            title=f"y{i}",
            text="alpha beta gamma " + " ".join(f"word{i}_{j}" for j in range(40)),
        )
    query = "alpha beta gamma delta"
    fused = service.search(ALICE, query, rerank=False, limit=10)
    reranked = service.search(ALICE, query, rerank=True, limit=10)
    assert doc_ids(fused)[0] == "a"
    # The lexical reranker rewards full query coverage, promoting B.
    assert doc_ids(reranked)[0] == "b"


def test_lexical_reranker_prefers_coverage_over_repetition():
    reranker = LexicalReranker()
    scores = reranker.rerank(
        "alpha beta gamma",
        ["alpha alpha alpha alpha", "alpha beta gamma plus other words"],
    )
    assert scores[1] > scores[0]


def test_cross_encoder_reranker_callable_and_http():
    callable_reranker = CrossEncoderReranker(
        scorer=lambda query, docs: [float(len(doc)) for doc in docs]
    )
    assert callable_reranker.rerank("q", ["a", "abcd"]) == [1.0, 4.0]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "results": [
                    {"index": 1, "relevance_score": 0.9},
                    {"index": 0, "relevance_score": 0.1},
                ]
            },
        )

    http_reranker = CrossEncoderReranker(
        endpoint="https://rerank.example/v1/rerank",
        api_key="test-key-value",
        client=httpx.Client(transport=httpx.MockTransport(handler), trust_env=False),
    )
    assert http_reranker.rerank("q", ["first", "second"]) == [0.1, 0.9]

    failing = CrossEncoderReranker(
        endpoint="https://rerank.example/v1/rerank",
        api_key="test-key-value",
        client=httpx.Client(
            transport=httpx.MockTransport(lambda req: httpx.Response(500)),
            trust_env=False,
        ),
    )
    with pytest.raises(RerankError) as excinfo:
        failing.rerank("q", ["doc"])
    assert "test-key-value" not in str(excinfo.value)


# -- refusal and answer ---------------------------------------------------


def test_refusal_for_unrelated_query_and_pass_for_related():
    service = make_service()
    service.ingest(
        ALICE,
        document_id="leave",
        title="Annual Leave",
        text="Employees get twenty days of annual leave each year. "
        "Leave requests need manager approval.",
        visibility="tenant",
    )
    related = service.search(ALICE, "annual leave days")
    assert related["refused"] is False
    assert doc_ids(related) == ["leave"]

    for unrelated in ("quantum chromodynamics lattice", "火星殖民计划"):
        outcome = service.search(ALICE, unrelated)
        assert outcome["refused"] is True
        assert outcome["results"] == []

    # A stricter caller-supplied threshold refuses even the related query.
    strict = service.search(ALICE, "annual leave days", min_score=0.99)
    assert strict["refused"] is True


def test_answer_is_extractive_with_citations_and_refuses_cleanly():
    service = make_service()
    service.ingest(
        ALICE,
        document_id="policy",
        title="报销政策",
        text="员工报销需要在三十天内提交发票。差旅报销包含机票和酒店费用。",
        visibility="tenant",
    )
    outcome = service.answer(ALICE, "报销需要提交什么")
    assert outcome["refused"] is False
    assert "[policy#0]" in outcome["answer"]
    assert "发票" in outcome["answer"]
    assert outcome["citations"] == ["[policy#0]"]

    refused = service.answer(ALICE, "火星殖民计划")
    assert refused["refused"] is True
    assert refused["citations"] == []
    assert "无法回答" in refused["answer"]


# -- PostgreSQL store (SQL generation only; no live database) -------------


class FakeCursor:
    def __init__(self, connection):
        self._connection = connection
        self.rowcount = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def execute(self, sql, params=None):
        self._connection.calls.append((sql, params))
        self.rowcount = self._connection.rowcount

    def executemany(self, sql, rows):
        self._connection.calls.append((sql, list(rows)))
        self.rowcount = len(self._connection.calls[-1][1])

    def fetchall(self):
        return self._connection.rows


class FakeConnection:
    def __init__(self, rows=None, rowcount=0):
        self.calls = []
        self.rows = rows or []
        self.rowcount = rowcount
        self.committed = False

    def cursor(self):
        return FakeCursor(self)

    def commit(self):
        self.committed = True


def fake_store(connection: FakeConnection) -> PostgresKnowledgeStore:
    @contextmanager
    def factory():
        yield connection

    return PostgresKnowledgeStore(dimensions=8, connection_factory=factory)


def test_postgres_store_upsert_and_delete_sql():
    connection = FakeConnection(rowcount=2)
    store = fake_store(connection)
    service = KnowledgeService(
        store,
        HashEmbeddingProvider(dimensions=8),
    )
    service.ingest(
        ALICE,
        document_id="doc",
        title="报销政策",
        text="员工报销需要提交发票",
        visibility="shared",
        shared_with=["bob"],
        groups=["engineering"],
        metadata={"source": "handbook"},
    )
    delete_sql, delete_params = connection.calls[0]
    assert "DELETE FROM knowledge_chunks" in delete_sql
    assert delete_params == ("tenant-1", "alice", "doc")
    insert_sql, rows = connection.calls[1]
    assert "INSERT INTO knowledge_chunks" in insert_sql
    assert "%s::vector" in insert_sql
    (row,) = rows
    assert row[3] == "doc"
    assert "报销" in row[7]  # tokenized_text carries CJK bigrams
    assert row[8] == "shared"
    assert row[9] == ["bob"]
    assert row[10] == ["engineering"]
    assert row[12].startswith("[") and row[12].endswith("]")
    assert connection.committed is True

    assert store.delete_document("tenant-1", "alice", "doc") == 2


def test_postgres_store_search_sql_has_acl_vector_and_lexical():
    row = {
        "chunk_id": "chk_1",
        "tenant_id": "tenant-1",
        "owner_id": "alice",
        "document_id": "doc",
        "chunk_index": 0,
        "title": "报销政策",
        "text": "员工报销需要提交发票",
        "visibility": "tenant",
        "shared_with": [],
        "allowed_groups": ["engineering"],
        "metadata": {"source": "handbook"},
        "embedding": "[0.1,0.2,0.3]",
        "vector_score": 0.9,
        "lexical_score": 0.05,
    }
    connection = FakeConnection(rows=[row])
    store = fake_store(connection)
    candidates = store.search_candidates(
        BOB,
        query_text="报销发票",
        query_embedding=[0.1, 0.2, 0.3],
        groups=["engineering"],
        mode="hybrid",
        candidate_limit=10,
    )
    (sql, params), = connection.calls
    # ACL predicate, vector distance and lexical rank are all in one query.
    assert "tenant_id = %s" in sql
    assert "visibility = 'tenant'" in sql
    assert "ANY(shared_with)" in sql
    assert "allowed_groups && %s::text[]" in sql
    assert "embedding <=> %s::vector" in sql
    assert "ts_rank(search_tsv" in sql
    assert params[:4] == ["tenant-1", "bob", "bob", ["engineering"]]
    (candidate,) = candidates
    assert candidate.chunk.citation == "[doc#0]"
    assert candidate.chunk.embedding == (0.1, 0.2, 0.3)
    assert candidate.vector_score == 0.9
    assert candidate.lexical_score == 0.05


def test_migration_matches_store_schema():
    sql = Path("migrations/007_knowledge_base.sql").read_text(encoding="utf-8")
    assert "CREATE TABLE IF NOT EXISTS knowledge_chunks" in sql
    assert "embedding vector(1536)" in sql
    assert "search_tsv TSVECTOR" in sql
    assert "shared_with TEXT[]" in sql
    assert "allowed_groups TEXT[]" in sql
    assert "vector_cosine_ops" in sql
