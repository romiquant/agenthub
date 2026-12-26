"""MCP stdio server entrypoint: python -m app.mcp

Serves Connector Runtime tools to an MCP client over stdio. Execution is
bound to a claimed task lease supplied via environment:

  AGENTHUB_MCP_TASK_ID, AGENTHUB_MCP_TENANT_ID, AGENTHUB_MCP_USER_ID,
  AGENTHUB_MCP_ATTEMPT, AGENTHUB_MCP_WORKER_ID, AGENTHUB_MCP_FENCING_TOKEN

The Tool Ledger re-validates that lease before every dispatch, so stale or
forged values cannot execute tools.
"""

import logging
import os
import sys
from uuid import UUID

from app.config import get_settings
from app.connectors.factory import create_connector_runtime
from app.mcp.integration import context_from_lease, make_worker_mcp_server
from app.mcp.server import run_stdio
from app.runtime.repository import PostgresTaskRepository
from app.runtime.tool_ledger import ToolExecutionLedger
from app.runtime.worker import WorkerService

logging.basicConfig(level=logging.WARNING, stream=sys.stderr)


def main() -> int:
    required = [
        "AGENTHUB_MCP_TASK_ID",
        "AGENTHUB_MCP_TENANT_ID",
        "AGENTHUB_MCP_USER_ID",
        "AGENTHUB_MCP_WORKER_ID",
        "AGENTHUB_MCP_FENCING_TOKEN",
    ]
    missing = [name for name in required if not os.getenv(name)]
    if missing:
        print(f"missing required environment: {', '.join(missing)}", file=sys.stderr)
        return 2
    settings = get_settings()
    connector_runtime = create_connector_runtime(settings)
    worker = WorkerService(
        PostgresTaskRepository(settings), lease_seconds=settings.worker_lease_seconds
    )
    context = context_from_lease(
        worker,
        task_id=UUID(os.environ["AGENTHUB_MCP_TASK_ID"]),
        tenant_id=os.environ["AGENTHUB_MCP_TENANT_ID"],
        user_id=os.environ["AGENTHUB_MCP_USER_ID"],
        attempt=int(os.getenv("AGENTHUB_MCP_ATTEMPT", "1")),
        worker_id=os.environ["AGENTHUB_MCP_WORKER_ID"],
        fencing_token=int(os.environ["AGENTHUB_MCP_FENCING_TOKEN"]),
        tool_ledger=ToolExecutionLedger(settings),
    )
    server = make_worker_mcp_server(connector_runtime, context)
    try:
        run_stdio(server)
    finally:
        connector_runtime.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
