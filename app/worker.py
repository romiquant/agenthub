"""Worker process entrypoint: python -m app.worker

Claims durable tasks, executes registered Skills through the multi-agent
runtime, heartbeats leases, and reclaims tasks from disappeared Workers.
"""

import logging
import os
import signal
import socket
import threading

from app.agent.factory import create_agent_runtime
from app.agent.skills import register_agent_skills
from app.config import Settings, get_settings
from app.connectors.factory import create_connector_runtime
from app.runtime.repository import PostgresTaskRepository
from app.runtime.runner import RetryPolicy, TaskHandlerRegistry, WorkerLoop
from app.runtime.tool_ledger import ToolExecutionLedger
from app.runtime.workspace import WorkspaceManager
from app.observability import init_observability, shutdown_observability
from app.runtime.worker import WorkerService

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("agenthub.worker")


def build_worker_loop(settings: Settings) -> tuple[WorkerLoop, object]:
    repository = PostgresTaskRepository(settings)
    worker = WorkerService(repository, lease_seconds=settings.worker_lease_seconds)
    connector_runtime = create_connector_runtime(settings)

    knowledge_service = None
    if settings.rag_enabled:
        try:
            from app.rag.factory import create_knowledge_service

            knowledge_service = create_knowledge_service(settings)
        except Exception:
            logger.warning("knowledge service unavailable; RAG disabled", exc_info=True)

    memory_service = None
    if settings.openai_api_key:
        try:
            from app.dependencies import get_memory_service

            memory_service = get_memory_service()
        except Exception:
            logger.warning("memory service unavailable; continuing without it", exc_info=True)

    agent_runtime = create_agent_runtime(
        settings, connector_runtime, knowledge_service=knowledge_service
    )
    handlers = TaskHandlerRegistry()
    register_agent_skills(handlers, agent_runtime)

    worker_id = (
        settings.worker_id
        or os.getenv("HOSTNAME")
        or f"{socket.gethostname()}-{os.getpid()}"
    )[:128]
    loop = WorkerLoop(
        worker,
        handlers,
        worker_id,
        heartbeat_interval=settings.worker_heartbeat_seconds,
        tool_ledger=ToolExecutionLedger(settings),
        memory_service=memory_service,
        retry_policy=RetryPolicy(
            base_delay_seconds=settings.retry_base_delay_seconds,
            max_delay_seconds=settings.retry_max_delay_seconds,
        ),
        recovery_backoff_seconds=settings.worker_recovery_backoff_seconds,
        workspace_manager=WorkspaceManager(settings.worker_workspace_dir or None),
    )
    return loop, connector_runtime


def main() -> None:
    settings = get_settings()
    init_observability(settings)
    loop, connector_runtime = build_worker_loop(settings)
    stop_event = threading.Event()

    def _stop(signum, _frame):
        logger.info("received signal %s; finishing current task then stopping", signum)
        stop_event.set()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    logger.info("worker starting (lease=%ss)", settings.worker_lease_seconds)
    try:
        loop.run_forever(stop_event, idle_poll_interval=settings.worker_poll_seconds)
    finally:
        close = getattr(connector_runtime, "close", None)
        if callable(close):
            close()
        shutdown_observability()
        logger.info("worker stopped")


if __name__ == "__main__":
    main()
