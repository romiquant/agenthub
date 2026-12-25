from uuid import UUID

import pytest

from app.auth import Principal
from app.runtime.repository import InMemoryTaskRepository, TaskNotFound
from app.runtime.service import TaskService
from app.runtime.state import TaskStatus


def test_submit_creates_pending_task_and_event():
    repository = InMemoryTaskRepository()
    service = TaskService(repository)
    principal = Principal(tenant_id="tenant-a", user_id="alice")

    task = service.submit(
        principal,
        "skill_execution",
        {"skill_id": "incident-investigation", "prompt": "check consumer lag"},
    )

    assert task["state"] == TaskStatus.PENDING.value
    assert task["version"] == 0
    assert task["tenant_id"] == "tenant-a"
    assert task["user_id"] == "alice"
    assert task["input"]["skill_id"] == "incident-investigation"
    assert repository.events == [
        {
            "task_id": task["id"],
            "event_type": "TASK_CREATED",
            "from_state": None,
            "to_state": TaskStatus.PENDING.value,
            "task_version": 0,
        }
    ]


def test_task_reads_are_scoped_to_authenticated_tenant_and_user():
    repository = InMemoryTaskRepository()
    service = TaskService(repository)
    owner = Principal(tenant_id="tenant-a", user_id="alice")
    attacker = Principal(tenant_id="tenant-b", user_id="alice")
    task = service.submit(owner, "skill_execution", {"prompt": "hello"})

    assert service.get(owner, UUID(task["id"]))["id"] == task["id"]
    with pytest.raises(TaskNotFound):
        service.get(attacker, UUID(task["id"]))


def test_cancel_pending_task_is_idempotent():
    repository = InMemoryTaskRepository()
    service = TaskService(repository)
    principal = Principal(tenant_id="tenant-a", user_id="alice")
    task = service.submit(principal, "skill_execution", {"prompt": "hello"})
    task_id = UUID(task["id"])

    cancelled = service.cancel(principal, task_id)
    repeated = service.cancel(principal, task_id)

    assert cancelled["state"] == TaskStatus.CANCELLED.value
    assert cancelled["version"] == 1
    assert repeated["state"] == TaskStatus.CANCELLED.value
    assert repeated["version"] == 1
    assert [event["event_type"] for event in repository.events] == [
        "TASK_CREATED",
        "TASK_CANCELLED",
    ]


def test_running_task_cancellation_is_cooperative_and_idempotent():
    repository = InMemoryTaskRepository()
    service = TaskService(repository)
    principal = Principal(tenant_id="tenant-a", user_id="alice")
    task = service.submit(principal, "skill_execution", {"prompt": "hello"})
    task_id = UUID(task["id"])
    key = (principal.tenant_id, principal.user_id, task_id)
    repository._rows[key]["state"] = TaskStatus.RUNNING.value

    requested = service.cancel(principal, task_id)
    repeated = service.cancel(principal, task_id)

    assert requested["state"] == TaskStatus.RUNNING.value
    assert requested["cancel_requested_at"] is not None
    assert requested["version"] == 1
    assert repeated["version"] == 1
    assert repository.events[-1]["event_type"] == "CANCEL_REQUESTED"
    assert len(repository.events) == 2
