from functools import lru_cache

from app.config import get_settings
from app.memory.factory import create_memory_provider
from app.memory.lock import PostgresFactLock
from app.memory.service import MemoryService
from app.runtime.repository import PostgresTaskRepository
from app.observability_service import ObservabilityService
from app.runtime.service import TaskService
from app.runtime.tool_ledger import ToolExecutionLedger
from app.channels.repository import PostgresChannelRepository
from app.channels.service import ConversationService
from app.identity import IdentityService, PostgresUserRepository
from datetime import timedelta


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



@lru_cache
def get_conversation_service() -> ConversationService:
    return ConversationService(
        PostgresChannelRepository(get_settings()), get_task_service()
    )


@lru_cache
def get_identity_service() -> IdentityService:
    settings = get_settings()
    return IdentityService(
        PostgresUserRepository(settings),
        PostgresChannelRepository(settings),
        auto_provision=settings.auth_auto_provision_users,
        binding_code_ttl=timedelta(minutes=settings.binding_code_ttl_minutes),
    )


@lru_cache
def get_observability_service() -> ObservabilityService:
    settings = get_settings()
    return ObservabilityService(
        PostgresTaskRepository(settings),
        ToolExecutionLedger(settings),
        PostgresChannelRepository(settings),
    )
