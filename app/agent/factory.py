"""Build the Agent runtime from settings (shared by Worker and tests)."""

import logging

from app.agent.context import ContextBudget
from app.agent.llm import FakeLLMProvider, LLMProvider, OpenAICompatibleProvider
from pathlib import Path

from app.agent.runtime import AgentRuntime
from app.agent.skill_registry import (
    SkillRegistry,
    load_skill_packages,
    validate_against_connectors,
)
from app.agent.skills import builtin_skill_registry
from app.config import Settings
from app.connectors.base import ToolPermission
from app.connectors.factory import ConnectorRuntime
from app.connectors.router import ToolRouter

logger = logging.getLogger("agenthub.agent")


def create_llm_provider(settings: Settings) -> LLMProvider:
    mode = settings.llm_mode.lower()
    api_key = settings.llm_api_key or settings.openai_api_key
    if mode == "fake":
        logger.info("using deterministic fake LLM provider (offline mode)")
        return FakeLLMProvider()
    if mode in {"auto", "openai"}:
        if not api_key:
            raise ValueError(
                "no LLM API key configured: set LLM_API_KEY or OPENAI_API_KEY "
                "(or LLM_MODE=fake for the offline eval provider)"
            )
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
    definitions = connector_runtime.registry.list_tools()
    # Read-only Skills by default: WRITE tools (e.g. sandboxed code
    # execution) join the allow-list only by explicit deployment decision.
    allowed_tools = {
        definition.name
        for definition in definitions
        if definition.permission == ToolPermission.READ
    }
    allowed_permissions = {ToolPermission.READ}
    if settings.agent_allow_code_execution:
        allowed_tools |= {
            definition.name
            for definition in definitions
            if definition.permission == ToolPermission.WRITE
        }
        allowed_permissions.add(ToolPermission.WRITE)
    engine = settings.agent_engine.lower()
    if engine == "langgraph":
        try:
            from app.agent.langgraph_engine import LangGraphAgentRuntime
        except ImportError as exc:
            raise ValueError(
                "AGENT_ENGINE=langgraph requires the optional dependency; "
                'install it with: pip install -e ".[agent-langgraph]"'
            ) from exc
        runtime_cls: type[AgentRuntime] = LangGraphAgentRuntime
    elif engine == "native":
        runtime_cls = AgentRuntime
    else:  # Settings Literal normally rejects this earlier.
        raise ValueError(f"unknown agent_engine: {settings.agent_engine}")
    logger.info("using %s agent orchestration engine", engine)
    skill_registry = build_skill_registry(settings, connector_runtime)
    runtime = runtime_cls(
        llm=llm or create_llm_provider(settings),
        router=ToolRouter(connector_runtime.registry),
        allowed_tools=allowed_tools,
        # Skills run read-only by default; write tools require an explicit
        # deployment decision, never a task-input decision.
        allowed_permissions=allowed_permissions,
        knowledge_service=knowledge_service,
        max_steps=settings.agent_max_steps,
        context_budget=ContextBudget(
            total_tokens=settings.agent_context_total_tokens,
            reserved_output_tokens=settings.agent_context_reserved_output_tokens,
            reserved_system_tokens=settings.agent_context_reserved_system_tokens,
            memory_ratio=settings.agent_context_memory_ratio,
            knowledge_ratio=settings.agent_context_knowledge_ratio,
            observations_ratio=settings.agent_context_observations_ratio,
            candidate_limit=settings.agent_context_candidate_limit,
        ),
    )
    runtime.skill_registry = skill_registry
    return runtime


def build_skill_registry(
    settings: Settings, connector_runtime: ConnectorRuntime
) -> SkillRegistry:
    """Built-in Skills plus validated on-disk packages.

    The permission ceiling follows the deployment grant: READ by
    default, WRITE only when code execution is explicitly enabled.
    Built-ins declaring tools whose connector is not configured are
    kept (the runtime intersection simply yields no tools); packages
    are strict and fail startup on unknown tools or excess permission.
    """
    ceiling = (
        ToolPermission.WRITE
        if settings.agent_allow_code_execution
        else ToolPermission.READ
    )
    registry = builtin_skill_registry()
    for skill in registry.list_skills():
        declared = [t for t in skill.definition.allowed_tools if t != "*"]
        if all(connector_runtime.registry.get_tool(t) for t in declared):
            validate_against_connectors(
                skill.definition, connector_runtime.registry, max_permission=ceiling
            )
    if settings.skill_packages_dir:
        loaded = load_skill_packages(
            Path(settings.skill_packages_dir),
            registry,
            connectors=connector_runtime.registry,
            max_permission=ceiling,
        )
        logger.info("loaded %d skill packages", len(loaded))
    return registry
