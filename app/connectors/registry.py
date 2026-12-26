from dataclasses import dataclass
from typing import Any

from app.connectors.base import ToolDefinition, ToolExecutor


@dataclass(frozen=True)
class RegisteredTool:
    definition: ToolDefinition
    executor: ToolExecutor


class ConnectorRegistry:
    """Explicit registration only; no task-controlled dynamic imports or code loading."""

    def __init__(self):
        self._tools: dict[str, RegisteredTool] = {}

    def register_tool(self, definition: ToolDefinition, executor: ToolExecutor) -> None:
        if not definition.name or len(definition.name) > 256:
            raise ValueError("tool name must contain 1 to 256 characters")
        if not definition.connector or len(definition.connector) > 128:
            raise ValueError("connector name must contain 1 to 128 characters")
        if definition.name in self._tools:
            raise ValueError(f"tool '{definition.name}' is already registered")
        if not callable(getattr(executor, "invoke", None)):
            raise TypeError("tool executor must define invoke(arguments, context)")
        self._tools[definition.name] = RegisteredTool(definition, executor)

    def get_tool(self, name: str) -> RegisteredTool | None:
        return self._tools.get(name)

    def list_tools(self) -> list[ToolDefinition]:
        return [registered.definition for registered in self._tools.values()]

    def invoke(
        self,
        name: str,
        arguments: Any,
        context: Any,
    ) -> dict[str, Any]:
        registered = self.get_tool(name)
        if registered is None:
            raise KeyError(name)
        return registered.executor.invoke(arguments, context)
