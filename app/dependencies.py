from functools import lru_cache

from app.config import get_settings
from app.memory.factory import create_memory_provider
from app.memory.lock import PostgresFactLock
from app.memory.service import MemoryService


@lru_cache
def get_memory_service() -> MemoryService:
    settings = get_settings()
    return MemoryService(
        create_memory_provider(settings),
        fact_lock=PostgresFactLock(settings),
    )
