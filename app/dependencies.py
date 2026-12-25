from functools import lru_cache

from app.config import get_settings
from app.memory.factory import create_memory_provider
from app.memory.service import MemoryService


@lru_cache
def get_memory_service() -> MemoryService:
    return MemoryService(create_memory_provider(get_settings()))
