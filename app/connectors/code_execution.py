"""Sandboxed Python code execution as a governed connector tool.

Registered as ``code.execute_python`` with WRITE permission: it never joins
a read-only Skill allow-list unless a deployment explicitly grants it.
Execution happens inside bubblewrap namespaces bound to the current task
workspace; artifacts written to /workspace remain available to later steps
of the same attempt and are removed with the workspace afterwards.
"""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.connectors.base import (
    ConnectorExecutionContext,
    ConnectorExecutionError,
    ToolDefinition,
    ToolOutcome,
    ToolPermission,
    ToolSideEffect,
)
from app.connectors.registry import ConnectorRegistry
from app.runtime.sandbox import SandboxExecutor, SandboxUnavailable

TOOL_NAME = "code.execute_python"


class CodeExecutionArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str = Field(min_length=1, max_length=20_000)


class CodeExecutionConnector:
    def __init__(self, sandbox: SandboxExecutor):
        self._sandbox = sandbox

    def register(self, registry: ConnectorRegistry) -> None:
        registry.register_tool(
            ToolDefinition(
                name=TOOL_NAME,
                connector="code",
                description=(
                    "Execute Python code in a network-isolated sandbox bound "
                    "to the task workspace (/workspace). No host filesystem, "
                    "credentials or network access."
                ),
                arguments_model=CodeExecutionArguments,
                permission=ToolPermission.WRITE,
                side_effect=ToolSideEffect.NON_IDEMPOTENT_WRITE,
                idempotency_supported=False,
            ),
            self,
        )

    def invoke(
        self,
        arguments: CodeExecutionArguments,
        context: ConnectorExecutionContext,
    ) -> dict[str, Any]:
        if context.workspace_path is None:
            raise ConnectorExecutionError(
                "SANDBOX_WORKSPACE_UNAVAILABLE", ToolOutcome.FAILED
            )
        try:
            result = self._sandbox.execute_python(arguments.code, context.workspace_path)
        except SandboxUnavailable as exc:
            raise ConnectorExecutionError(
                "SANDBOX_UNAVAILABLE", ToolOutcome.FAILED
            ) from exc
        return result.to_dict()
