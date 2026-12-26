import os
from pathlib import Path

from app.config import DEFAULT_MEM0_CUSTOM_INSTRUCTIONS, Settings
from app.memory.provider import Mem0Provider


def create_memory_provider(settings: Settings) -> Mem0Provider:
    # The Mem0 package reads this variable at import time. Settings also reads
    # .env, so set the resolved value before importing the SDK.
    os.environ.setdefault("MEM0_TELEMETRY", str(settings.mem0_telemetry).lower())
    from mem0 import Memory

    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is required to initialize the Mem0 LLM and embedder")

    history_path = Path(settings.mem0_history_db_path)
    history_path.parent.mkdir(parents=True, exist_ok=True)

    custom_instructions = (
        settings.mem0_custom_instructions.strip() or DEFAULT_MEM0_CUSTOM_INSTRUCTIONS
    )
    config = {
        "llm": {
            "provider": "openai",
            "config": {
                "api_key": settings.openai_api_key,
                "model": settings.mem0_llm_model,
            },
        },
        "embedder": {
            "provider": "openai",
            "config": {
                "api_key": settings.openai_api_key,
                "model": settings.embedding_model,
                "embedding_dims": settings.embedding_dims,
            },
        },
        "vector_store": {
            "provider": "pgvector",
            "config": {
                "host": settings.postgres_host,
                "port": settings.postgres_port,
                "dbname": settings.postgres_db,
                "user": settings.postgres_user,
                "password": settings.postgres_password,
                "collection_name": settings.mem0_collection,
                "embedding_model_dims": settings.embedding_dims,
            },
        },
        "history_db_path": settings.mem0_history_db_path,
        "custom_instructions": custom_instructions,
    }
    return Mem0Provider(Memory.from_config(config))
