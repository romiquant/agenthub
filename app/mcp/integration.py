"""Wire the MCP server to the Connector Router + Tool Ledger.

Every MCP-originated tool call executes under a claimed task's lease, so
allow-list, permission class, argument validation, idempotency and UNKNOWN
protection are identical to internally originated calls.
"""

import hashlib
import json
import threading
from typing import Any
from uuid import UUID

from app.connectors.base import ToolPermission
from app.connectors.factory import ConnectorRuntime
from app.connectors.router import ToolRouter
from app.mcp.server import McpServer
from app.runtime.runner import WorkerExecutionContext
from app.runtime.worker import WorkerService


def make_worker_mcp_server(
    connector_runtime: ConnectorRuntime,
    worker_context: WorkerExecutionContext,
    *,
    allowed_tools: set[str] | frozenset[str] | None = None,
    allowed_permissions: set[ToolPermission] | frozenset[ToolPermission] | None = None,
) -> McpServer:
    router = ToolRouter(connector_runtime.registry)
    tools = (
        frozenset(allowed_tools)
        if allowed_tools is not None
        else frozenset(
            definition.name for definition in connector_runtime.registry.list_tools()
        )
    )
    permissions = (
        frozenset(allowed_permissions)
        if allowed_permissions is not None
        else frozenset({ToolPermission.READ})
    )

    def execute_tool(
        tool_name: str, arguments: dict[str, Any], tool_call_id: str
    ) -> dict[str, Any]:
        # Deterministic idempotency: a retried MCP call with the same
        # arguments maps to the same ledger record instead of re-executing.
        fingerprint = hashlib.sha256(
            json.dumps(
                {"tool": tool_name, "arguments": arguments},
                sort_keys=True,
                ensure_ascii=False,
            ).encode("utf-8")
        ).hexdigest()[:32]
        # The MCP layer generates a fresh call id per request, so deduplication
        # keys off the argument fingerprint: an identical retried call within
        # the same task returns the ledger-cached result. Write tools are not
        # exposed by default, so this cannot suppress a distinct mutation
        # unless a deployment explicitly grants WRITE and accepts the rule.
        stable_call_id = f"mcp:{fingerprint}"
        return router.execute(
            tool_name=tool_name,
            arguments=arguments,
            tool_call_id=stable_call_id,
            idempotency_key=stable_call_id,
            allowed_tools=tools,
            allowed_permissions=permissions,
            worker_context=worker_context,
        )

    return McpServer(
        connector_runtime.registry,
        execute_tool,
        allowed_tools=tools,
        allowed_permissions=permissions,
    )


def context_from_lease(
    worker: WorkerService,
    *,
    task_id: UUID,
    tenant_id: str,
    user_id: str,
    attempt: int,
    worker_id: str,
    fencing_token: int,
    tool_ledger,
) -> WorkerExecutionContext:
    """Rebuild an execution context for a claimed task.

    The synthesized task dict is never trusted on its own: the Tool Ledger
    re-validates the live lease (owner + fencing token + expiry) in the
    database before any dispatch.
    """
    task = {
        "id": str(task_id),
        "tenant_id": tenant_id,
        "user_id": user_id,
        "attempt": attempt,
        "fencing_token": fencing_token,
        "task_type": "mcp_session",
        "input": {},
    }
    return WorkerExecutionContext(
        worker,
        worker_id,
        task,
        threading.Event(),
        threading.Event(),
        tool_ledger,
        None,
    )
