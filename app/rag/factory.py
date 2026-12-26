"""Build the knowledge service from settings."""

import logging

from app.config import Settings
from app.rag.embeddings import HashEmbeddingProvider, OpenAIEmbeddingProvider
from app.rag.service import KnowledgeService
from app.rag.store import PostgresKnowledgeStore

logger = logging.getLogger("agenthub.rag")


def create_knowledge_service(settings: Settings) -> KnowledgeService:
    mode = settings.rag_embedding_mode.lower()
    api_key = settings.llm_api_key or settings.openai_api_key
    if mode == "openai" or (mode == "auto" and api_key):
        if not api_key:
            raise ValueError(
                "RAG_EMBEDDING_MODE=openai requires LLM_API_KEY or OPENAI_API_KEY"
            )
        provider = OpenAIEmbeddingProvider(
            api_key,
            model=settings.embedding_model,
            dimensions=settings.embedding_dims,
        )
    elif mode in {"auto", "hash"}:
        logger.info("using offline hash embeddings for knowledge base")
        provider = HashEmbeddingProvider(dimensions=settings.embedding_dims)
    else:
        raise ValueError(f"unknown rag_embedding_mode: {settings.rag_embedding_mode}")
    store = PostgresKnowledgeStore(settings=settings, dimensions=settings.embedding_dims)
    return KnowledgeService(
        store=store,
        embedding_provider=provider,
        refusal_threshold=settings.rag_min_score,
    )
