"""Skill handlers registered with the Worker."""

from typing import Any

from app.agent.runtime import AgentRuntime
from app.runtime.runner import TaskHandlerRegistry, WorkerExecutionContext

CODE_ANALYSIS_TASK_TYPE = "code_analysis"
AGENT_EXECUTION_TASK_TYPE = "agent_execution"


def make_code_analysis_handler(runtime: AgentRuntime):
    """Code-analysis Skill: read an allow-listed repository and report.

    Task input: {"goal": str, "repository": "owner/repo",
    "paths": ["README.md", ...]}. All reads go through the Connector
    Router + Tool Ledger; the report is produced by the multi-agent
    runtime and verified by the Reviewer role.
    """

    def handler(task: dict[str, Any], context: WorkerExecutionContext) -> dict[str, Any]:
        task_input = task.get("input") or {}
        if not task_input.get("repository"):
            raise ValueError("code_analysis task requires input.repository")
        result = runtime.run(task, context)
        result["skill"] = CODE_ANALYSIS_TASK_TYPE
        result["repository"] = task_input["repository"]
        return result

    return handler


def make_agent_execution_handler(runtime: AgentRuntime):
    def handler(task: dict[str, Any], context: WorkerExecutionContext) -> dict[str, Any]:
        result = runtime.run(task, context)
        result["skill"] = AGENT_EXECUTION_TASK_TYPE
        return result

    return handler


def register_agent_skills(handlers: TaskHandlerRegistry, runtime: AgentRuntime) -> None:
    handlers.register(CODE_ANALYSIS_TASK_TYPE, make_code_analysis_handler(runtime))
    handlers.register(AGENT_EXECUTION_TASK_TYPE, make_agent_execution_handler(runtime))
