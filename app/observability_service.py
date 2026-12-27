"""Aggregate metrics and audit reads over existing stores.

Metrics derive from the task table, tool ledger and approvals -- the
audit source of truth -- not from traces (which may be sampled or
dropped). Everything is tenant-scoped; cross-tenant reads look like
not-found.
"""

from typing import Any
from uuid import UUID

from app.auth import Principal
from app.runtime.repository import TaskNotFound


class ObservabilityService:
    def __init__(self, task_repository: Any, tool_ledger: Any,
                 channel_repository: Any):
        self._tasks = task_repository
        self._ledger = tool_ledger
        self._channels = channel_repository

    def summary(self, principal: Principal) -> dict[str, Any]:
        tenant_id = principal.tenant_id
        tasks = self._tasks.task_summary(tenant_id)
        tools = self._ledger.execution_summary(tenant_id)
        approvals = self._channels.approval_summary(tenant_id)
        terminal = tasks["succeeded"] + tasks["failed"] + tasks["cancelled"]
        tool_total = tools["total"]
        return {
            "tenant_id": tenant_id,
            "tasks": {
                **tasks,
                "success_rate": (
                    tasks["succeeded"] / terminal if terminal else None
                ),
            },
            "tools": {
                **tools,
                "error_rate": (
                    tools["failed"] / tool_total if tool_total else None
                ),
                "unknown_rate": (
                    tools["unknown"] / tool_total if tool_total else None
                ),
            },
            "approvals": approvals,
        }

    def checkpoints(
        self, principal: Principal, task_id: UUID, limit: int = 200
    ) -> list[dict[str, Any]]:
        rows = self._tasks.list_checkpoints(
            principal.tenant_id, task_id, limit=limit
        )
        if rows is None:
            raise TaskNotFound
        return rows

    def tool_executions(
        self, principal: Principal, task_id: UUID, limit: int = 200
    ) -> list[dict[str, Any]]:
        rows = self._ledger.list_executions(
            principal.tenant_id, task_id, limit=limit
        )
        if rows is None:
            raise TaskNotFound
        return rows
