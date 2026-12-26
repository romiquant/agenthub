from uuid import UUID

import pytest

from app.auth import Principal
from app.runtime.repository import (
    CancellationRequested,
    InMemoryTaskRepository,
    LeaseLost,
)
from app.runtime.service import TaskService
from app.runtime.state import TaskStatus
from app.runtime.worker import WorkerService


def setup_task():
    repository = InMemoryTaskRepository()
    tasks = TaskService(repository)
    principal = Principal(tenant_id="tenant-a", user_id="alice")
    task = tasks.submit(principal, "skill_execution", {"prompt": "analyze logs"})
    worker = WorkerService(repository, lease_seconds=30)
    return repository, tasks, principal, task, worker


def test_worker_claim_heartbeat_and_fenced_success():
    repository, tasks, principal, task, worker = setup_task()
    claimed = worker.claim_next("worker-a")

    assert claimed is not None
    assert claimed["id"] == task["id"]
    assert claimed["state"] == TaskStatus.RUNNING.value
    assert claimed["attempt"] == 1
    assert claimed["version"] == 1
    assert claimed["fencing_token"] == 1
    assert claimed["lease_owner"] == "worker-a"

    no_second_claim = worker.claim_next("worker-b")
    assert no_second_claim is None

    heartbeat = worker.heartbeat(
        UUID(task["id"]),
        "worker-a",
        claimed["fencing_token"],
    )
    assert heartbeat["version"] == 1
    assert heartbeat["lease_owner"] == "worker-a"

    finished = worker.succeed(
        UUID(task["id"]),
        "worker-a",
        claimed["fencing_token"],
        {"summary": "consumer lag is caused by slow database writes"},
    )
    assert finished["state"] == TaskStatus.SUCCEEDED.value
    assert finished["version"] == 2
    assert finished["result"]["summary"].startswith("consumer lag")
    assert finished["lease_owner"] is None
    assert [event["event_type"] for event in repository.events] == [
        "TASK_CREATED",
        "TASK_CLAIMED",
        "TASK_SUCCEEDED",
    ]

    public_task = tasks.get(principal, UUID(task["id"]))
    assert public_task["state"] == TaskStatus.SUCCEEDED.value
    assert "lease_owner" not in public_task
    assert "fencing_token" not in public_task


def test_stale_worker_token_cannot_heartbeat_or_finish():
    repository, _, _, task, worker = setup_task()
    claimed = worker.claim_next("worker-a")
    assert claimed is not None

    with pytest.raises(LeaseLost):
        worker.heartbeat(UUID(task["id"]), "worker-a", claimed["fencing_token"] + 1)

    with pytest.raises(LeaseLost):
        worker.succeed(UUID(task["id"]), "worker-a", claimed["fencing_token"] + 1)

    stored = repository._rows[
        ("tenant-a", "alice", UUID(task["id"]))
    ]
    assert stored["state"] == TaskStatus.RUNNING.value
    assert stored["version"] == 1
    assert len(repository.events) == 2


def test_expired_worker_lease_cannot_heartbeat_or_finish():
    repository, _, _, task, worker = setup_task()
    claimed = worker.claim_next("worker-a")
    assert claimed is not None

    stored = repository._rows[("tenant-a", "alice", UUID(task["id"]))]
    stored["lease_expires_at"] = "2000-01-01T00:00:00+00:00"

    with pytest.raises(LeaseLost):
        worker.heartbeat(UUID(task["id"]), "worker-a", claimed["fencing_token"])

    with pytest.raises(LeaseLost):
        worker.succeed(UUID(task["id"]), "worker-a", claimed["fencing_token"])

    assert stored["state"] == TaskStatus.RUNNING.value
    assert stored["version"] == 1
    assert len(repository.events) == 2


def test_worker_must_acknowledge_cancel_request():
    repository, tasks, principal, task, worker = setup_task()
    claimed = worker.claim_next("worker-a")
    assert claimed is not None

    requested = tasks.cancel(principal, UUID(task["id"]))
    assert requested["state"] == TaskStatus.RUNNING.value
    assert requested["cancel_requested_at"] is not None

    with pytest.raises(CancellationRequested):
        worker.succeed(UUID(task["id"]), "worker-a", claimed["fencing_token"])

    cancelled = worker.acknowledge_cancellation(
        UUID(task["id"]),
        "worker-a",
        claimed["fencing_token"],
    )
    assert cancelled["state"] == TaskStatus.CANCELLED.value
    assert cancelled["version"] == 3
    assert [event["event_type"] for event in repository.events] == [
        "TASK_CREATED",
        "TASK_CLAIMED",
        "CANCEL_REQUESTED",
        "TASK_CANCELLED",
    ]


def test_worker_service_validates_lease_duration_and_identity():
    repository = InMemoryTaskRepository()
    with pytest.raises(ValueError):
        WorkerService(repository, lease_seconds=4)

    worker = WorkerService(repository)
    with pytest.raises(ValueError):
        worker.claim_next("")



def test_worker_checkpoints_are_append_only_and_latest_is_restored():
    repository, _, _, task, worker = setup_task()
    claimed = worker.claim_next("worker-a")
    assert claimed is not None
    task_id = UUID(task["id"])
    token = claimed["fencing_token"]

    first = worker.save_checkpoint(
        task_id,
        "worker-a",
        token,
        {"node": "plan", "completed": ["load_config"]},
    )
    second = worker.save_checkpoint(
        task_id,
        "worker-a",
        token,
        {"node": "analyze", "completed": ["load_config", "query_metrics"]},
    )

    assert first["attempt"] == 1
    assert first["sequence"] == 1
    assert second["sequence"] == 2
    assert len(repository.checkpoints[task_id]) == 2

    latest = worker.get_latest_checkpoint(task_id, "worker-a", token)
    assert latest is not None
    assert latest["id"] == second["id"]
    assert latest["payload"]["node"] == "analyze"


def test_stale_or_expired_worker_cannot_write_or_read_checkpoints():
    repository, _, _, task, worker = setup_task()
    claimed = worker.claim_next("worker-a")
    assert claimed is not None
    task_id = UUID(task["id"])

    with pytest.raises(LeaseLost):
        worker.save_checkpoint(
            task_id,
            "worker-a",
            claimed["fencing_token"] + 1,
            {"node": "stale"},
        )

    with pytest.raises(ValueError):
        worker.save_checkpoint(
            task_id,
            "worker-a",
            claimed["fencing_token"],
            {"payload": float("nan")},
        )

    with pytest.raises(ValueError, match="credential"):
        worker.save_checkpoint(
            task_id,
            "worker-a",
            claimed["fencing_token"],
            {"api_key": "not-even-a-real-key"},
        )

    stored = repository._rows[("tenant-a", "alice", task_id)]
    stored["lease_expires_at"] = "2000-01-01T00:00:00+00:00"

    with pytest.raises(LeaseLost):
        worker.save_checkpoint(
            task_id,
            "worker-a",
            claimed["fencing_token"],
            {"node": "expired"},
        )

    with pytest.raises(LeaseLost):
        worker.get_latest_checkpoint(task_id, "worker-a", claimed["fencing_token"])

    assert repository.checkpoints.get(task_id, []) == []



def test_checkpoint_size_limit_and_safe_secret_reference():
    repository, _, _, task, worker = setup_task()
    claimed = worker.claim_next("worker-a")
    assert claimed is not None
    task_id = UUID(task["id"])
    token = claimed["fencing_token"]

    with pytest.raises(ValueError, match="1 MiB"):
        worker.save_checkpoint(
            task_id,
            "worker-a",
            token,
            {"large": "x" * (1_048_577)},
        )

    saved = worker.save_checkpoint(
        task_id,
        "worker-a",
        token,
        {"credential_ref": "vault://agenthub/dev/credential-1"},
    )
    assert saved["sequence"] == 1
