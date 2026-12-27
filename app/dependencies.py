from functools import lru_cache

from app.config import get_settings
from app.memory.factory import create_memory_provider
from app.memory.lock import PostgresFactLock
from app.memory.service import MemoryService
from app.runtime.repository import PostgresTaskRepository
from app.runtime.service import TaskService


@lru_cache
def get_memory_service() -> MemoryService:
    settings = get_settings()
    return MemoryService(
        create_memory_provider(settings),
        fact_lock=PostgresFactLock(settings),
    )



@lru_cache
def get_task_service() -> TaskService:
    return TaskService(PostgresTaskRepository(get_settings()))


@lru_cache
def get_skill_registry():
    from app.agent.factory import build_skill_registry
    from app.connectors.factory import create_connector_runtime

    settings = get_settings()
    return build_skill_registry(settings, create_connector_runtime(settings))


@lru_cache
def get_knowledge_service():
    from app.rag.factory import create_knowledge_service

    return create_knowledge_service(get_settings())

