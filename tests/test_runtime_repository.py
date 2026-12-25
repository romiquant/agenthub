import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

import psycopg
import pytest

from app.auth import Principal
from app.config import get_settings
from app.runtime.repository import PostgresTaskRepository
from app.runtime.state import TaskStatus


pytestmark = [
    pytest.mark.postgres,
    pytest.mark.skipif(
        os.getenv("RUN_POSTGRES_LOCK_TESTS") != "1",
        reason="set RUN_POSTGRES_LOCK_TESTS=1 to test task persistence against PostgreSQL",
    ),
]


@pytest.fixture(scope="module", autouse=True)
def create_runtime_schema():
    settings = get_settings()
    migration = Path(__file__).resolve().parents[1] / "migrations" / "002_agent_runtime.sql"
    connection_info = {
        "host": settings.postgres_host,
        "port": settings.postgres_port,
        "dbname": settings.postgres_db,
        "user": settings.postgres_user,
        "password": settings.postgres_password,
        "connect_timeout": 5,
    }
    with psycopg.connect(**connection_info) as connection:
        connection.execute(migration.read_text(encoding="utf-8"), prepare=False)


def _event_count(task_id: str) -> int:
    settings = get_settings()
    with psycopg.connect(
        host=settings.postgres_host,
        port=settings.postgres_port,
        dbname=settings.postgres_db,
        user=settings.postgres_user,
        password=settings.postgres_password,
    ) as connection:
        row = connection.execute(
            "SELECT COUNT(*) FROM agent_task_events WHERE task_id = %s",
            (task_id,),
        ).fetchone()
    return row[0]


def test_postgres_task_create_get_and_tenant_isolation():
    repository = PostgresTaskRepository(get_settings())
    owner = Principal(tenant_id="runtime-test", user_id=f"user-{uuid4().hex}")
    task = repository.create_task(
        owner,
        "skill_execution",
        {"skill_id": "incident-investigation", "prompt": "Check lag"},
    )

    assert task["state"] == TaskStatus.PENDING.value
    assert task["version"] == 0
    assert task["input"]["skill_id"] == "incident-investigation"
    assert repository.get_task(owner, __import__("uuid").UUID(task["id"]))["id"] == task["id"]

    other_tenant = Principal(tenant_id="another-tenant", user_id=owner.user_id)
    assert repository.get_task(other_tenant, __import__("uuid").UUID(task["id"])) is None
    assert _event_count(task["id"]) == 1


def test_postgres_cancel_pending_is_atomic_and_idempotent():
    repository = PostgresTaskRepository(get_settings())
    owner = Principal(tenant_id="runtime-test", user_id=f"user-{uuid4().hex}")
    task = repository.create_task(owner, "skill_execution", {"prompt": "cancel me"})
    task_id = __import__("uuid").UUID(task["id"])

    first = repository.cancel_task(owner, task_id)
    second = repository.cancel_task(owner, task_id)

    assert first["state"] == TaskStatus.CANCELLED.value
    assert first["version"] == 1
    assert second["version"] == 1
    assert _event_count(task["id"]) == 2


def test_postgres_running_cancel_sets_cooperative_signal():
    repository = PostgresTaskRepository(get_settings())
    settings = get_settings()
    owner = Principal(tenant_id="runtime-test", user_id=f"user-{uuid4().hex}")
    task = repository.create_task(owner, "skill_execution", {"prompt": "running task"})
    task_id = __import__("uuid").UUID(task["id"])

    with psycopg.connect(
        host=settings.postgres_host,
        port=settings.postgres_port,
        dbname=settings.postgres_db,
        user=settings.postgres_user,
        password=settings.postgres_password,
    ) as connection:
        connection.execute(
            "UPDATE agent_tasks SET state = 'RUNNING', started_at = NOW() WHERE id = %s",
            (task_id,),
        )

    cancelled = repository.cancel_task(owner, task_id)
    repeated = repository.cancel_task(owner, task_id)

    assert cancelled["state"] == TaskStatus.RUNNING.value
    assert cancelled["cancel_requested_at"] is not None
    assert cancelled["version"] == 1
    assert repeated["version"] == 1
    assert _event_count(task["id"]) == 2


def test_concurrent_postgres_cancellation_writes_one_event():
    repository = PostgresTaskRepository(get_settings())
    owner = Principal(tenant_id="runtime-test", user_id=f"user-{uuid4().hex}")
    task = repository.create_task(owner, "skill_execution", {"prompt": "parallel cancel"})
    task_id = __import__("uuid").UUID(task["id"])

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: repository.cancel_task(owner, task_id), range(4)))

    assert all(item["state"] == TaskStatus.CANCELLED.value for item in results)
    assert {item["version"] for item in results} == {1}
    assert _event_count(task["id"]) == 2
