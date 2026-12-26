from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol
from uuid import UUID

from pydantic import BaseModel


class ToolPermission(StrEnum):
    READ = "read"
    WRITE = "write"
    ADMIN = "admin"


class ToolSideEffect(StrEnum):
    READ_ONLY = "READ_ONLY"
    IDEMPOTENT_WRITE = "IDEMPOTENT_WRITE"
    NON_IDEMPOTENT_WRITE = "NON_IDEMPOTENT_WRITE"


class ToolOutcome(StrEnum):
    FAILED = "FAILED"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    connector: str
    description: str
    arguments_model: type[BaseModel]
    permission: ToolPermission
    side_effect: ToolSideEffect
    idempotency_supported: bool = False


@dataclass(frozen=True)
class ConnectorExecutionContext:
    task_id: UUID
    tenant_id: str
    user_id: str
    attempt: int
    worker_id: str
    fencing_token: int
    workspace_path: Path | None = None


class ToolExecutor(Protocol):
    def invoke(
        self,
        arguments: BaseModel,
        context: ConnectorExecutionContext,
    ) -> dict[str, Any]: ...


class ConnectorExecutionError(Exception):
    def __init__(self, code: str, outcome: ToolOutcome):
        super().__init__(code)
        self.code = code
        self.outcome = outcome


class ToolNotFound(Exception):
    pass


class ToolPermissionDenied(Exception):
    pass


class ToolInputInvalid(Exception):
    pass


class ToolReconciliationRequired(Exception):
    def __init__(self, tool_call_id: str, status: str):
        super().__init__("Tool call requires reconciliation before dispatch")
        self.tool_call_id = tool_call_id
        self.status = status
