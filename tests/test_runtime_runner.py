import time
from uuid import UUID

import pytest

from app.auth import Principal
from app.runtime.repository import InMemoryTaskRepository, LeaseLost
from app.runtime.runner import (
    TaskCancellationRequested,
    TaskHandlerRegistry,
    WorkerLeaseLost,
    WorkerLoop,
)
from app.runtime.service import TaskService
from app.runtime.state import TaskStatus
from app.runtime.worker import WorkerService


def create_runtime():
    repository = InMemoryTaskRepository()
    tasks = TaskService(repository)
    principal = Principal(tenant_id="runner-tenant", user_id="runner-user")
    worker = WorkerService(repository, lease_seconds=30)
    return repository, tasks, principal, worker


def test_worker_loop_executes_registered_handler_and_saves_result_and_checkpoint():
    repository, tasks, principal, worker = create_runtime()
    task = tasks.submit(principal, "skill_execution", {"prompt": "inspect logs"})
    handlers = TaskHandlerRegistry()

    def handler(claimed_task, context):
        checkpoint = context.save_checkpoint(
            {"node": "analysis_complete", "completed": ["load_logs"]}
        )
        return {"summary": "No error burst found", "checkpoint_id": checkpoint["id"]}

    handlers.register("skill_execution", handler)
    loop = WorkerLoop(worker, handlers, "runner-a", heartbeat_interval=0.05)

    outcome = loop.run_once()

    assert outcome["status"] == "succeeded"
    assert outcome["task"]["state"] == TaskStatus.SUCCEEDED.value
    assert outcome["task"]["result"]["summary"] == "No error burst found"
    stored = repository._rows[("runner-tenant", "runner-user", UUID(task["id"]))]
    assert stored["state"] == TaskStatus.SUCCEEDED.value
    assert len(repository.checkpoints[UUID(task["id"])]) == 1


def test_worker_loop_fails_unknown_task_type_without_dynamic_import():
    repository, tasks, principal, worker = create_runtime()
    task = tasks.submit(principal, "not_registered", {"module": "attacker.module"})
    loop = WorkerLoop(worker, TaskHandlerRegistry(), "runner-a", heartbeat_interval=0.05)

    outcome = loop.run_once()

    assert outcome["status"] == "failed"
    assert outcome["error"] == {"code": "UNSUPPORTED_TASK_TYPE"}
    stored = repository._rows[("runner-tenant", "runner-user", UUID(task["id"]))]
    assert stored["state"] == TaskStatus.FAILED.value


def test_worker_loop_propagates_cancellation_to_handler_and_acknowledges_it():
    repository, tasks, principal, worker = create_runtime()
    task = tasks.submit(principal, "skill_execution", {"prompt": "long task"})
    handlers = TaskHandlerRegistry()

    def handler(claimed_task, context):
        tasks.cancel(principal, UUID(claimed_task["id"]))
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            context.ensure_active()
            time.sleep(0.01)
        raise AssertionError("cancellation was not propagated")

    handlers.register("skill_execution", handler)
    loop = WorkerLoop(worker, handlers, "runner-a", heartbeat_interval=0.01)

    outcome = loop.run_once()

    assert outcome["status"] == "cancelled"
    assert outcome["task"]["state"] == TaskStatus.CANCELLED.value
    stored = repository._rows[("runner-tenant", "runner-user", UUID(task["id"]))]
    assert stored["state"] == TaskStatus.CANCELLED.value


def test_worker_loop_marks_handler_failure_without_storing_raw_exception():
    repository, tasks, principal, worker = create_runtime()
    task = tasks.submit(principal, "skill_execution", {"prompt": "bad task"})
    handlers = TaskHandlerRegistry()

    def handler(_task, _context):
        raise RuntimeError("sensitive upstream response must not be stored")

    handlers.register("skill_execution", handler)
    loop = WorkerLoop(worker, handlers, "runner-a", heartbeat_interval=0.05)

    outcome = loop.run_once()

    assert outcome["status"] == "failed"
    assert outcome["error"] == {
        "code": "TASK_HANDLER_FAILED",
        "error_type": "RuntimeError",
    }
    assert "sensitive upstream" not in str(outcome)
    stored = repository._rows[("runner-tenant", "runner-user", UUID(task["id"]))]
    assert stored["state"] == TaskStatus.FAILED.value
    assert "message" not in stored["error"]


def test_worker_loop_does_not_write_after_lease_loss():
    repository, tasks, principal, base_worker = create_runtime()
    task = tasks.submit(principal, "skill_execution", {"prompt": "lease loss"})
    handlers = TaskHandlerRegistry()

    class LeaseLostWorker(WorkerService):
        def heartbeat(self, task_id, worker_id, fencing_token):
            raise LeaseLost

    worker = LeaseLostWorker(repository._repository, lease_seconds=30)

    def handler(_task, context):
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            context.ensure_active()
            time.sleep(0.01)
        return {"must_not_persist": True}

    handlers.register("skill_execution", handler)
    loop = WorkerLoop(worker, handlers, "runner-a", heartbeat_interval=0.01)

    outcome = loop.run_once()

    assert outcome["status"] == "lease_lost"
    stored = repository._rows[("runner-tenant", "runner-user", UUID(task["id"]))]
    assert stored["state"] == TaskStatus.RUNNING.value
    assert stored["result"] is None


def test_worker_loop_requires_heartbeat_interval_shorter_than_lease():
    _, _, _, worker = create_runtime()
    with pytest.raises(ValueError, match="shorter than the Worker lease"):
        WorkerLoop(worker, TaskHandlerRegistry(), "runner-a", heartbeat_interval=30)
