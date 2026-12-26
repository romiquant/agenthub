from typing import Any

from pydantic import ValidationError

from app.connectors.base import (
    ConnectorExecutionContext,
    ConnectorExecutionError,
    ToolInputInvalid,
    ToolNotFound,
    ToolPermission,
    ToolPermissionDenied,
    ToolReconciliationRequired,
    ToolOutcome,
)
from app.connectors.registry import ConnectorRegistry
from app.runtime.runner import WorkerExecutionContext


class ToolRouter:
    def __init__(self, registry: ConnectorRegistry):
        self._registry = registry

    def execute(
        self,
        *,
        tool_name: str,
        arguments: dict[str, Any],
        tool_call_id: str,
        idempotency_key: str,
        allowed_tools: set[str] | frozenset[str],
        allowed_permissions: set[ToolPermission] | frozenset[ToolPermission],
        worker_context: WorkerExecutionContext,
    ) -> dict[str, Any]:
        if tool_name not in allowed_tools:
            raise ToolPermissionDenied("Tool is not in the active Skill capability allow-list")

        registered = self._registry.get_tool(tool_name)
        if registered is None:
            raise ToolNotFound(tool_name)
        if registered.definition.permission not in allowed_permissions:
            raise ToolPermissionDenied("Tool permission class is not granted to the active Skill")

        try:
            validated = registered.definition.arguments_model.model_validate(arguments)
        except ValidationError as exc:
            raise ToolInputInvalid("Tool arguments do not match the registered input schema") from exc

        task = worker_context.task
        try:
            workspace_path = worker_context.workspace.path
        except (AttributeError, RuntimeError):
            workspace_path = None
        execution_context = ConnectorExecutionContext(
            workspace_path=workspace_path,
            task_id=worker_context.task_id,
            tenant_id=task["tenant_id"],
            user_id=task["user_id"],
            attempt=worker_context.attempt,
            worker_id=worker_context.worker_id,
            fencing_token=worker_context.fencing_token,
        )
        decision = worker_context.begin_tool_call(
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            idempotency_key=idempotency_key,
            side_effect_class=registered.definition.side_effect.value,
            idempotency_supported=registered.definition.idempotency_supported,
            request=validated.model_dump(mode="json"),
        )
        action = decision.get("decision")
        record = decision.get("record") or {}
        if action == "CACHED_RESULT":
            result = record.get("result")
            if not isinstance(result, dict):
                raise ToolReconciliationRequired(tool_call_id, "SUCCEEDED_WITHOUT_RESULT")
            return result
        if action != "EXECUTE":
            raise ToolReconciliationRequired(
                tool_call_id,
                str(record.get("status", "UNKNOWN")),
            )

        try:
            result = registered.executor.invoke(validated, execution_context)
            if not isinstance(result, dict):
                raise ConnectorExecutionError(
                    "CONNECTOR_RETURNED_INVALID_RESULT",
                    ToolOutcome.FAILED,
                )
        except ConnectorExecutionError as exc:
            worker_context.complete_tool_call(
                tool_call_id=tool_call_id,
                outcome=exc.outcome.value,
                error={"code": exc.code},
            )
            raise
        except Exception as exc:
            worker_context.complete_tool_call(
                tool_call_id=tool_call_id,
                outcome="UNKNOWN",
                error={"code": "CONNECTOR_UNEXPECTED_ERROR", "error_type": type(exc).__name__},
            )
            raise ConnectorExecutionError(
                "CONNECTOR_UNEXPECTED_ERROR",
                ToolOutcome.UNKNOWN,
            ) from exc

        worker_context.complete_tool_call(
            tool_call_id=tool_call_id,
            outcome="SUCCEEDED",
            result=result,
        )
        return result
