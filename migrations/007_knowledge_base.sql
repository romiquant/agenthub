-- Hybrid-retrieval knowledge base (app/rag).
--
-- Embedding width is 1536, matching Settings.embedding_dims and the default
-- text-embedding-3-small model. The offline HashEmbeddingProvider defaults
-- to 384 dimensions for the in-memory store; to use it against PostgreSQL,
-- construct it with dimensions=1536 (and PostgresKnowledgeStore likewise),
-- or ALTER the column width and re-embed every chunk. Changing width always
-- requires re-embedding: vectors from different providers/models are not
-- comparable even at the same width.
--
-- Lexical search runs over tokenized_text: the application writes its own
-- tokens (English words plus CJK unigrams/bigrams, space-joined), so the
-- 'simple' tsvector configuration gives usable Chinese BM25-style recall
-- (ts_rank) without a segmentation extension such as zhparser/pg_jieba.

CREATE TABLE IF NOT EXISTS knowledge_chunks (
    chunk_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    owner_id TEXT NOT NULL,
    document_id TEXT NOT NULL,
    chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
    title TEXT NOT NULL,
    text TEXT NOT NULL,
    tokenized_text TEXT NOT NULL,
    search_tsv TSVECTOR GENERATED ALWAYS AS (
        to_tsvector('simple', tokenized_text)
    ) STORED,
    visibility TEXT NOT NULL DEFAULT 'private'
        CHECK (visibility IN ('private', 'tenant', 'shared')),
    shared_with TEXT[] NOT NULL DEFAULT '{}',
    allowed_groups TEXT[] NOT NULL DEFAULT '{}',
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding vector(1536) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (tenant_id, owner_id, document_id, chunk_index)
);

-- Document replace/delete and owner-scoped lookups.
CREATE INDEX IF NOT EXISTS idx_knowledge_chunks_document
    ON knowledge_chunks (tenant_id, owner_id, document_id);

-- Tenant-wide visibility scans.
CREATE INDEX IF NOT EXISTS idx_knowledge_chunks_tenant_visibility
    ON knowledge_chunks (tenant_id, visibility);

-- ACL array containment (shared_with / allowed_groups).
CREATE INDEX IF NOT EXISTS idx_knowledge_chunks_shared_with
    ON knowledge_chunks USING GIN (shared_with);
CREATE INDEX IF NOT EXISTS idx_knowledge_chunks_allowed_groups
    ON knowledge_chunks USING GIN (allowed_groups);

-- Lexical candidate recall.
CREATE INDEX IF NOT EXISTS idx_knowledge_chunks_search_tsv
    ON knowledge_chunks USING GIN (search_tsv);

-- Vector candidate recall (cosine distance). Note: HNSW is approximate and
-- the ACL predicate is applied around it; for very selective ACLs the
-- planner may need a larger candidate limit / ef_search to fill results.
CREATE INDEX IF NOT EXISTS idx_knowledge_chunks_embedding_hnsw
    ON knowledge_chunks USING HNSW (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
