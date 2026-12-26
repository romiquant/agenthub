"""Hybrid-retrieval RAG: embeddings, chunking, ACL-aware store, reranking."""

from app.rag.chunking import ChunkConfig, split_text
from app.rag.embeddings import (
    EmbeddingError,
    EmbeddingProvider,
    HashEmbeddingProvider,
    OpenAIEmbeddingProvider,
    cosine_similarity,
)
from app.rag.rerank import (
    CrossEncoderReranker,
    LexicalReranker,
    RerankError,
    Reranker,
)
from app.rag.service import (
    DEFAULT_REFUSAL_THRESHOLD,
    CredentialContentRejected,
    DocumentNotFound,
    KnowledgeError,
    KnowledgeService,
)
from app.rag.store import (
    Candidate,
    InMemoryKnowledgeStore,
    KnowledgeChunk,
    KnowledgeStore,
    PostgresKnowledgeStore,
    Visibility,
    bm25_scores,
    is_visible,
)
from app.rag.tokenize import tokenize

__all__ = [
    "DEFAULT_REFUSAL_THRESHOLD",
    "Candidate",
    "ChunkConfig",
    "CredentialContentRejected",
    "CrossEncoderReranker",
    "DocumentNotFound",
    "EmbeddingError",
    "EmbeddingProvider",
    "HashEmbeddingProvider",
    "InMemoryKnowledgeStore",
    "KnowledgeChunk",
    "KnowledgeError",
    "KnowledgeService",
    "KnowledgeStore",
    "LexicalReranker",
    "OpenAIEmbeddingProvider",
    "PostgresKnowledgeStore",
    "RerankError",
    "Reranker",
    "Visibility",
    "bm25_scores",
    "cosine_similarity",
    "is_visible",
    "split_text",
    "tokenize",
]
