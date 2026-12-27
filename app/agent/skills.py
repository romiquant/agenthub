"""Built-in declarative Skills and their Worker handlers.

Skills are declarations (see ``skill_registry``); the handler is a thin
adapter that resolves the declared version, hands the declaration to the
runtime for enforcement, and tags the result. Adding a Skill means
registering a declaration, not writing a new handler.
"""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.agent.runtime import AgentRuntime
from app.agent.skill_registry import (
    RegisteredSkill,
    SkillBudget,
    SkillDefinition,
    SkillRegistry,
)
from app.connectors.base import ToolPermission
from app.runtime.runner import TaskHandlerRegistry, WorkerExecutionContext

CODE_ANALYSIS_TASK_TYPE = "code_analysis"
AGENT_EXECUTION_TASK_TYPE = "agent_execution"


class CodeAnalysisInput(BaseModel):
    model_config = ConfigDict(extra="allow")

    goal: str = ""
    repository: str = Field(pattern=r"^[^/\s]+/[^/\s]+$")
    paths: list[str] = Field(default_factory=list, max_length=32)
    skill_version: str | None = None


class AgentExecutionInput(BaseModel):
    model_config = ConfigDict(extra="allow")

    goal: str = ""
    prompt: str = ""
    question: str = ""
    skill_version: str | None = None


class AgentSkillOutput(BaseModel):
    model_config = ConfigDict(extra="allow")

    summary: str = Field(min_length=1)
    findings: list[str] = Field(default_factory=list)
    skill: str
    skill_version: str


def builtin_skill_registry() -> SkillRegistry:
    registry = SkillRegistry()
    registry.register(
        RegisteredSkill(
            definition=SkillDefinition(
                name=CODE_ANALYSIS_TASK_TYPE,
                version="1.0.0",
                description=(
                    "Read an allow-listed GitHub repository and produce a "
                    "reviewed, evidence-cited analysis report."
                ),
                input_schema=CodeAnalysisInput.model_json_schema(),
                output_schema=AgentSkillOutput.model_json_schema(),
                allowed_tools=["github.get_repository", "github.get_file"],
                required_permission=ToolPermission.READ,
                system_prompt=(
                    "You analyze a GitHub repository using only the declared "
                    "read-only tools. Cite the files you read as evidence and "
                    "never invent repository contents."
                ),
                eval_dataset="evals/dataset.json#agent_tasks",
                budget=SkillBudget(timeout_seconds=300, max_steps=16, max_tokens=16384),
                default=True,
            ),
            input_model=CodeAnalysisInput,
            output_model=AgentSkillOutput,
        )
    )
    registry.register(
        RegisteredSkill(
            definition=SkillDefinition(
                name=AGENT_EXECUTION_TASK_TYPE,
                version="1.0.0",
                description=(
                    "Generic governed agent execution over every tool at or "
                    "below the deployment permission ceiling."
                ),
                input_schema=AgentExecutionInput.model_json_schema(),
                output_schema=AgentSkillOutput.model_json_schema(),
                allowed_tools=["*"],
                required_permission=ToolPermission.READ,
                system_prompt=(
                    "You complete the requested task with the declared tools, "
                    "grounding every claim in tool observations or retrieved "
                    "knowledge citations."
                ),
                eval_dataset="evals/dataset.json#agent_tasks",
                budget=SkillBudget(timeout_seconds=300, max_steps=16, max_tokens=16384),
                default=True,
            ),
            input_model=AgentExecutionInput,
            output_model=AgentSkillOutput,
        )
    )
    return registry


def make_skill_handler(runtime: AgentRuntime, registry: SkillRegistry, skill_name: str):
    def handler(task: dict[str, Any], context: WorkerExecutionContext) -> dict[str, Any]:
        task_input = task.get("input") or {}
        skill = registry.resolve(skill_name, task_input.get("skill_version"))
        result = runtime.run(task, context, skill=skill)
        if skill_name == CODE_ANALYSIS_TASK_TYPE:
            result["repository"] = task_input.get("repository")
        return result

    return handler


def register_agent_skills(
    handlers: TaskHandlerRegistry,
    runtime: AgentRuntime,
    registry: SkillRegistry | None = None,
) -> SkillRegistry:
    """Register one Worker handler per declared Skill name.

    The task type is the Skill name; ``input.skill_version`` pins a
    version, otherwise the registry default resolves.
    """
    registry = registry or getattr(runtime, "skill_registry", None) or builtin_skill_registry()
    for name in registry.names():
        handlers.register(name, make_skill_handler(runtime, registry, name))
    return registry
