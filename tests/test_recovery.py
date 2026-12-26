"""Fault-injection tests for lease recovery, checkpoint resume and retry."""

from datetime import datetime, timedelta, timezone
from uuid import UUID

import pytest
from pydantic import BaseModel

from app.auth import Principal
from app.connectors.base import (
    ToolDefinition,
    ToolPermission,
    ToolSideEffect,
)
from app.connectors.registry import ConnectorRegistry
from app.connectors.router import ToolRouter
from app.runtime.repository import InMemoryTaskRepository
from app.runtime.runner import (
    RetryPolicy,
    RetryableTaskError,
    TaskHandlerRegistry,
    WorkerLoop,
)
from app.runtime.service import TaskService
from app.runtime.state import TaskStatus
from app.runtime.tool_ledger import InMemoryToolExecutionLedger
from app.runtime.worker import WorkerService

PRINCIPAL = Principal(tenant_id="recovery-tenant", user_id="recovery-user")


def make_runtime(max_attempts=3):
    repository = InMemoryTaskRepository()
    tasks = TaskService(repository)
    worker = WorkerService(repository, lease_seconds=30)
    ledger = InMemoryToolExecutionLedger(repository)
    return repository, tasks, worker, ledger


def expire_lease(repository, task_id):
    row = repository._rows[(PRINCIPAL.tenant_id, PRINCIPAL.user_id, UUID(task_id))]
    row["lease_expires_at"] = (
        datetime.now(timezone.utc) - timedelta(seconds=1)
    ).isoformat()
    return row


class EchoArgs(BaseModel):
    value: str


class CountingExecutor:
    def __init__(self):
        self.calls = 0

    def invoke(self, arguments, context):
        self.calls += 1
        return {"echo": arguments.value, "call_number": self.calls}


def make_router(executor):
    registry = ConnectorRegistry()
    registry.register_tool(
        ToolDefinition(
            name="echo.run",
            connector="echo",
            description="Echo a value",
            arguments_model=EchoArgs,
            permission=ToolPermission.READ,
            side_effect=ToolSideEffect.READ_ONLY,
        ),
        executor,
    )
    return ToolRouter(registry)


def test_worker_disappears_task_reclaimed_resumes_and_tool_not_reexecuted():
    repository, tasks, worker, ledger = make_runtime()
    executor = CountingExecutor()
    router = make_router(executor)
    task = tasks.submit(PRINCIPAL, "skill_execution", {"prompt": "recover me"})

    # First Worker claims, runs a tool, checkpoints, then disappears
    # (no heartbeat, no finish) -- simulated by expiring its lease.
    claimed = worker.claim_next("worker-a")
    assert claimed["attempt"] == 1

    handlers = TaskHandlerRegistry()
    seen = {}

    def handler(claimed_task, context):
        seen["attempt"] = claimed_task["attempt"]
        seen["resume_state"] = context.resume_state
        seen["is_resumed"] = context.is_resumed
        result = router.execute(
            tool_name="echo.run",
            arguments={"value": "hello"},
            tool_call_id="call-1",
            idempotency_key="task:call-1",
            allowed_tools={"echo.run"},
            allowed_permissions={ToolPermission.READ},
            worker_context=context,
        )
        return {"tool_result": result, "resumed_from": context.resume_state}

    handlers.register("skill_execution", handler)

    # Drive attempt 1 manually through a context-like path: use the loop
    # machinery by claiming is already done, so emulate handler side effects
    # via a second claim after expiry instead. First, record tool success
    # and checkpoint under worker-a's lease.
    from app.runtime.runner import WorkerExecutionContext
    import threading

    context_a = WorkerExecutionContext(
        worker,
        "worker-a",
        claimed,
        threading.Event(),
        threading.Event(),
        ledger,
        None,
    )
    first_result = router.execute(
        tool_name="echo.run",
        arguments={"value": "hello"},
        tool_call_id="call-1",
        idempotency_key="task:call-1",
        allowed_tools={"echo.run"},
        allowed_permissions={ToolPermission.READ},
        worker_context=context_a,
    )
    assert first_result == {"echo": "hello", "call_number": 1}
    context_a.save_checkpoint(
        {"stage": "tool_done", "completed_steps": ["echo.run"]},
        checkpoint_type="agent_state",
    )

    expire_lease(repository, task["id"])

    loop_b = WorkerLoop(
        worker,
        handlers,
        "worker-b",
        heartbeat_interval=0.05,
        tool_ledger=ledger,
    )
    outcome = loop_b.run_once()

    assert outcome["status"] == "succeeded"
    assert seen["attempt"] == 2
    assert seen["is_resumed"] is True
    assert seen["resume_state"] == {
        "stage": "tool_done",
        "completed_steps": ["echo.run"],
    }
    # Cached ledger result: executor ran exactly once across both attempts.
    assert executor.calls == 1
    assert outcome["task"]["result"]["tool_result"] == {
        "echo": "hello",
        "call_number": 1,
    }
    events = [e["event_type"] for e in repository.events]
    assert "LEASE_EXPIRED_RECLAIMED" in events


def test_reclaim_exhausted_attempts_fails_task():
    repository, tasks, worker, _ = make_runtime()
    task = tasks.submit(PRINCIPAL, "skill_execution", {}, max_attempts=1)
    worker.claim_next("worker-a")
    expire_lease(repository, task["id"])

    reclaimed = repository.reclaim_expired_leases()

    assert len(reclaimed) == 1
    assert reclaimed[0]["state"] == TaskStatus.FAILED.value
    assert reclaimed[0]["error"]["code"] == "MAX_ATTEMPTS_EXCEEDED"
    assert worker.claim_next("worker-b") is None


def test_reclaim_cancel_requested_task_cancels():
    repository, tasks, worker, _ = make_runtime()
    task = tasks.submit(PRINCIPAL, "skill_execution", {})
    worker.claim_next("worker-a")
    tasks.cancel(PRINCIPAL, UUID(task["id"]))
    expire_lease(repository, task["id"])

    reclaimed = repository.reclaim_expired_leases()

    assert reclaimed[0]["state"] == TaskStatus.CANCELLED.value


def test_retryable_failure_schedules_backoff_then_succeeds():
    repository, tasks, worker, ledger = make_runtime()
    task = tasks.submit(PRINCIPAL, "skill_execution", {})
    attempts = []

    def handler(claimed_task, context):
        attempts.append(claimed_task["attempt"])
        if claimed_task["attempt"] == 1:
            context.save_checkpoint({"stage": "before_retry"})
            raise RetryableTaskError("UPSTREAM_TIMEOUT")
        return {"ok": True, "resumed": context.resume_state}

    handlers = TaskHandlerRegistry()
    handlers.register("skill_execution", handler)
    loop = WorkerLoop(
        worker,
        handlers,
        "worker-a",
        heartbeat_interval=0.05,
        tool_ledger=ledger,
        retry_policy=RetryPolicy(base_delay_seconds=60, max_delay_seconds=300),
    )

    first = loop.run_once()
    assert first["status"] == "retry_scheduled"
    assert first["delay_seconds"] == 60
    assert first["task"]["state"] == TaskStatus.PENDING.value
    # Not yet available: backoff is respected.
    assert loop.run_once()["status"] == "idle"

    row = repository._rows[(PRINCIPAL.tenant_id, PRINCIPAL.user_id, UUID(task["id"]))]
    row["available_at"] = datetime.now(timezone.utc).isoformat()

    second = loop.run_once()
    assert second["status"] == "succeeded"
    assert attempts == [1, 2]
    assert second["task"]["result"]["resumed"] == {"stage": "before_retry"}


def test_retry_exhaustion_fails_with_stable_error():
    repository, tasks, worker, _ = make_runtime()
    tasks.submit(PRINCIPAL, "skill_execution", {}, max_attempts=1)

    def handler(_task, _context):
        raise RetryableTaskError("UPSTREAM_TIMEOUT")

    handlers = TaskHandlerRegistry()
    handlers.register("skill_execution", handler)
    loop = WorkerLoop(worker, handlers, "worker-a", heartbeat_interval=0.05)

    outcome = loop.run_once()
    assert outcome["status"] == "failed"
    assert outcome["task"]["error"]["code"] == "UPSTREAM_TIMEOUT"


def test_unknown_tool_result_reconciled_then_cached():
    repository, tasks, worker, ledger = make_runtime()
    executor = CountingExecutor()
    tasks.submit(PRINCIPAL, "skill_execution", {})
    claimed = worker.claim_next("worker-a")

    import threading

    from app.runtime.runner import WorkerExecutionContext

    context = WorkerExecutionContext(
        worker, "worker-a", claimed, threading.Event(), threading.Event(), ledger, None
    )
    decision = context.begin_tool_call(
        tool_call_id="call-x",
        tool_name="echo.run",
        idempotency_key="task:call-x",
        side_effect_class="NON_IDEMPOTENT_WRITE",
        idempotency_supported=False,
        request={"value": "v"},
    )
    assert decision["decision"] == "EXECUTE"
    context.complete_tool_call(
        tool_call_id="call-x",
        outcome="UNKNOWN",
        error={"code": "CONNECTOR_TIMEOUT"},
    )

    # Blind re-execution is refused.
    again = context.begin_tool_call(
        tool_call_id="call-x",
        tool_name="echo.run",
        idempotency_key="task:call-x",
        side_effect_class="NON_IDEMPOTENT_WRITE",
        idempotency_supported=False,
        request={"value": "v"},
    )
    assert again["decision"] == "RECONCILIATION_REQUIRED"
    assert [c["tool_call_id"] for c in context.list_unknown_tool_calls()] == ["call-x"]

    reconciled = context.reconcile_tool_call(
        tool_call_id="call-x",
        outcome="SUCCEEDED",
        result={"echo": "v", "confirmed_externally": True},
        resolution_source="provider_status_api",
    )
    assert reconciled["status"] == "SUCCEEDED"
    assert reconciled["result"]["_reconciliation"]["reconciled_via"] == (
        "provider_status_api"
    )

    cached = context.begin_tool_call(
        tool_call_id="call-x",
        tool_name="echo.run",
        idempotency_key="task:call-x",
        side_effect_class="NON_IDEMPOTENT_WRITE",
        idempotency_supported=False,
        request={"value": "v"},
    )
    assert cached["decision"] == "CACHED_RESULT"
    assert executor.calls == 0


def test_stale_worker_fenced_out_after_recovery():
    repository, tasks, worker, _ = make_runtime()
    task = tasks.submit(PRINCIPAL, "skill_execution", {})
    first = worker.claim_next("worker-a")
    expire_lease(repository, task["id"])
    second = worker.claim_next("worker-b")
    assert second["attempt"] == 2
    assert second["fencing_token"] > first["fencing_token"]

    from app.runtime.repository import LeaseLost

    with pytest.raises(LeaseLost):
        worker.heartbeat(UUID(task["id"]), "worker-a", first["fencing_token"])
    with pytest.raises(LeaseLost):
        worker.succeed(
            UUID(task["id"]), "worker-a", first["fencing_token"], {"stale": True}
        )
