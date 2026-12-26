"""Build the Agent runtime from settings (shared by Worker and tests)."""

import logging

from app.agent.llm import FakeLLMProvider, LLMProvider, OpenAICompatibleProvider
from app.agent.runtime import AgentRuntime
from app.config import Settings
from app.connectors.base import ToolPermission
from app.connectors.factory import ConnectorRuntime
from app.connectors.router import ToolRouter

logger = logging.getLogger("agenthub.agent")


def create_llm_provider(settings: Settings) -> LLMProvider:
    mode = settings.llm_mode.lower()
    api_key = settings.llm_api_key or settings.openai_api_key
    if mode == "fake" or (mode == "auto" and not api_key):
        logger.info("using deterministic fake LLM provider (offline mode)")
        return FakeLLMProvider()
    if mode in {"auto", "openai"}:
        if not api_key:
            raise ValueError("LLM_MODE=openai requires LLM_API_KEY or OPENAI_API_KEY")
        return OpenAICompatibleProvider(
            api_key=api_key,
            model=settings.llm_model,
            base_url=settings.llm_base_url,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    raise ValueError(f"unknown llm_mode: {settings.llm_mode}")


def create_agent_runtime(
    settings: Settings,
    connector_runtime: ConnectorRuntime,
    *,
    knowledge_service=None,
    llm: LLMProvider | None = None,
) -> AgentRuntime:
    allowed_tools = {
        definition.name for definition in connector_runtime.registry.list_tools()
    }
    return AgentRuntime(
        llm=llm or create_llm_provider(settings),
        router=ToolRouter(connector_runtime.registry),
        allowed_tools=allowed_tools,
        # Skills run read-only by default; write tools require an explicit
        # deployment decision, never a task-input decision.
        allowed_permissions={ToolPermission.READ},
        knowledge_service=knowledge_service,
        max_steps=settings.agent_max_steps,
    )
