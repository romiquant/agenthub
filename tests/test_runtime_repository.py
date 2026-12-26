import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import UUID, uuid4

import psycopg
import pytest

from app.auth import Principal
from app.config import get_settings
from app.runtime.repository import (
    CancellationRequested,
    LeaseLost,
    PostgresTaskRepository,
)
from app.runtime.state import TaskStatus
from app.runtime.tool_ledger import (
    ToolCallConflict,
    ToolExecutionLedger,
    fingerprint_request,
)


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
    migrations_dir = Path(__file__).resolve().parents[1] / "migrations"
    migrations = [
        migrations_dir / "002_agent_runtime.sql",
        migrations_dir / "003_worker_lease.sql",
        migrations_dir / "004_task_checkpoints.sql",
        migrations_dir / "005_tool_execution_ledger.sql",
        migrations_dir / "006_task_recovery.sql",
        migrations_dir / "007_knowledge_base.sql",
    ]
    connection_info = {
        "host": settings.postgres_host,
        "port": settings.postgres_port,
        "dbname": settings.postgres_db,
        "user": settings.postgres_user,
        "password": settings.postgres_password,
        "connect_timeout": 5,
    }
    with psycopg.connect(**connection_info) as connection:
        for migration in migrations:
            connection.execute(migration.read_text(encoding="utf-8"), prepare=False)


@pytest.fixture(autouse=True)
def cleanup_runtime_test_tasks():
    settings = get_settings()
    connection_info = {
        "host": settings.postgres_host,
        "port": settings.postgres_port,
        "dbname": settings.postgres_db,
        "user": settings.postgres_user,
        "password": settings.postgres_password,
        "connect_timeout": 5,
    }

    def cleanup():
        with psycopg.connect(**connection_info) as connection:
            connection.execute(
                "DELETE FROM agent_tasks WHERE tenant_id LIKE 'runtime-%'"
            )

    cleanup()
    try:
        yield
    finally:
        cleanup()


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
    assert repository.get_task(owner, UUID(task["id"]))["id"] == task["id"]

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



def test_postgres_worker_claim_heartbeat_and_fenced_completion():
    repository = PostgresTaskRepository(get_settings())
    owner = Principal(tenant_id="runtime-worker-test", user_id=f"user-{uuid4().hex}")
    task = repository.create_task(owner, "skill_execution", {"prompt": "execute once"})

    claimed = repository.claim_next("worker-a", lease_seconds=30)
    assert claimed is not None
    assert claimed["id"] == task["id"]
    assert claimed["state"] == TaskStatus.RUNNING.value
    assert claimed["attempt"] == 1
    assert claimed["version"] == 1
    assert claimed["fencing_token"] == 1
    assert claimed["lease_owner"] == "worker-a"
    assert repository.claim_next("worker-b", lease_seconds=30) is None

    heartbeat = repository.heartbeat(
        UUID(task["id"]),
        "worker-a",
        claimed["fencing_token"],
        lease_seconds=30,
    )
    assert heartbeat["version"] == 1
    assert heartbeat["lease_owner"] == "worker-a"

    finished = repository.finish_task(
        UUID(task["id"]),
        "worker-a",
        claimed["fencing_token"],
        TaskStatus.SUCCEEDED,
        result={"summary": "completed"},
    )
    assert finished["state"] == TaskStatus.SUCCEEDED.value
    assert finished["version"] == 2
    assert finished["result"] == {"summary": "completed"}
    assert finished["lease_owner"] is None
    assert _event_count(task["id"]) == 3


def test_postgres_expired_or_stale_worker_lease_is_rejected():
    repository = PostgresTaskRepository(get_settings())
    settings = get_settings()
    owner = Principal(tenant_id="runtime-worker-test", user_id=f"user-{uuid4().hex}")
    task = repository.create_task(owner, "skill_execution", {"prompt": "expire lease"})
    claimed = repository.claim_next("worker-a", lease_seconds=30)
    assert claimed is not None

    with psycopg.connect(
        host=settings.postgres_host,
        port=settings.postgres_port,
        dbname=settings.postgres_db,
        user=settings.postgres_user,
        password=settings.postgres_password,
    ) as connection:
        connection.execute(
            "UPDATE agent_tasks SET lease_expires_at = NOW() - INTERVAL '1 second' WHERE id = %s",
            (UUID(task["id"]),),
        )

    with pytest.raises(LeaseLost):
        repository.heartbeat(
            UUID(task["id"]),
            "worker-a",
            claimed["fencing_token"],
            lease_seconds=30,
        )

    with pytest.raises(LeaseLost):
        repository.finish_task(
            UUID(task["id"]),
            "worker-a",
            claimed["fencing_token"],
            TaskStatus.SUCCEEDED,
            result={"should_not_write": True},
        )

    assert _event_count(task["id"]) == 2
    current = repository.get_task(owner, UUID(task["id"]))
    assert current["state"] == TaskStatus.RUNNING.value
    assert current["version"] == 1


def test_postgres_cancellation_requires_worker_acknowledgement():
    repository = PostgresTaskRepository(get_settings())
    owner = Principal(tenant_id="runtime-worker-test", user_id=f"user-{uuid4().hex}")
    task = repository.create_task(owner, "skill_execution", {"prompt": "cancel running"})
    claimed = repository.claim_next("worker-a", lease_seconds=30)
    assert claimed is not None

    requested = repository.cancel_task(owner, UUID(task["id"]))
    assert requested["state"] == TaskStatus.RUNNING.value
    assert requested["cancel_requested_at"] is not None

    with pytest.raises(CancellationRequested):
        repository.finish_task(
            UUID(task["id"]),
            "worker-a",
            claimed["fencing_token"],
            TaskStatus.SUCCEEDED,
            result={"late": True},
        )

    cancelled = repository.finish_task(
        UUID(task["id"]),
        "worker-a",
        claimed["fencing_token"],
        TaskStatus.CANCELLED,
    )
    assert cancelled["state"] == TaskStatus.CANCELLED.value
    assert cancelled["version"] == 3
    assert _event_count(task["id"]) == 4


def test_concurrent_workers_claim_distinct_pending_tasks():
    repository = PostgresTaskRepository(get_settings())
    owner = Principal(tenant_id="runtime-worker-test", user_id=f"user-{uuid4().hex}")
    tasks = [
        repository.create_task(owner, "skill_execution", {"sequence": index})
        for index in range(4)
    ]

    worker_ids = [f"worker-{index}" for index in range(4)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        claimed = list(
            pool.map(
                lambda worker_id: repository.claim_next(worker_id, lease_seconds=30),
                worker_ids,
            )
        )

    claimed_tasks = [task for task in claimed if task is not None]
    assert len(claimed_tasks) == len(tasks)
    assert len({task["id"] for task in claimed_tasks}) == len(tasks)
    assert {task["attempt"] for task in claimed_tasks} == {1}
    assert {task["fencing_token"] for task in claimed_tasks} == {1}



def test_postgres_worker_checkpoint_sequence_and_latest_snapshot():
    repository = PostgresTaskRepository(get_settings())
    owner = Principal(tenant_id="runtime-worker-test", user_id=f"user-{uuid4().hex}")
    task = repository.create_task(owner, "skill_execution", {"prompt": "checkpoint me"})
    claimed = repository.claim_next("checkpoint-worker", lease_seconds=30)
    assert claimed is not None
    task_id = UUID(task["id"])
    token = claimed["fencing_token"]

    first = repository.save_checkpoint(
        task_id,
        "checkpoint-worker",
        token,
        "runtime_state",
        1,
        {"node": "plan", "completed": ["load_config"]},
    )
    second = repository.save_checkpoint(
        task_id,
        "checkpoint-worker",
        token,
        "runtime_state",
        1,
        {"node": "analyze", "completed": ["load_config", "query_metrics"]},
    )

    assert first["attempt"] == 1
    assert first["sequence"] == 1
    assert second["sequence"] == 2

    latest = repository.get_latest_checkpoint(task_id, "checkpoint-worker", token)
    assert latest is not None
    assert latest["id"] == second["id"]
    assert latest["task_id"] == str(task_id)
    assert latest["payload"]["node"] == "analyze"


def test_postgres_stale_or_expired_worker_cannot_access_checkpoints():
    repository = PostgresTaskRepository(get_settings())
    settings = get_settings()
    owner = Principal(tenant_id="runtime-worker-test", user_id=f"user-{uuid4().hex}")
    task = repository.create_task(owner, "skill_execution", {"prompt": "expire checkpoint lease"})
    claimed = repository.claim_next("checkpoint-worker", lease_seconds=30)
    assert claimed is not None
    task_id = UUID(task["id"])
    token = claimed["fencing_token"]

    with pytest.raises(LeaseLost):
        repository.save_checkpoint(
            task_id,
            "checkpoint-worker",
            token + 1,
            "runtime_state",
            1,
            {"node": "stale"},
        )

    repository.save_checkpoint(
        task_id,
        "checkpoint-worker",
        token,
        "runtime_state",
        1,
        {"node": "latest-valid"},
    )

    with psycopg.connect(
        host=settings.postgres_host,
        port=settings.postgres_port,
        dbname=settings.postgres_db,
        user=settings.postgres_user,
        password=settings.postgres_password,
    ) as connection:
        connection.execute(
            "UPDATE agent_tasks SET lease_expires_at = clock_timestamp() - INTERVAL '1 second' WHERE id = %s",
            (task_id,),
        )

    with pytest.raises(LeaseLost):
        repository.save_checkpoint(
            task_id,
            "checkpoint-worker",
            token,
            "runtime_state",
            1,
            {"node": "expired"},
        )

    with pytest.raises(LeaseLost):
        repository.get_latest_checkpoint(task_id, "checkpoint-worker", token)

    assert _event_count(task["id"]) == 2



def _tool_ledger_count(task_id: str) -> int:
    settings = get_settings()
    with psycopg.connect(
        host=settings.postgres_host,
        port=settings.postgres_port,
        dbname=settings.postgres_db,
        user=settings.postgres_user,
        password=settings.postgres_password,
    ) as connection:
        row = connection.execute(
            "SELECT COUNT(*) FROM agent_tool_executions WHERE task_id = %s",
            (task_id,),
        ).fetchone()
    return row[0]


def _begin_tool(ledger, task, claimed, *, request=None, worker="ledger-worker"):
    payload = request or {"ticket": "create", "title": "Investigate lag"}
    return ledger.begin_call(
        UUID(task["id"]),
        worker,
        claimed["fencing_token"],
        tool_call_id="node:create-ticket:call-0",
        tool_name="jira.create_issue",
        idempotency_key=f"agenthub:{task['id']}:create-ticket:0",
        side_effect_class="NON_IDEMPOTENT_WRITE",
        idempotency_supported=False,
        request_fingerprint=fingerprint_request(payload),
    )


def test_postgres_tool_ledger_records_before_call_and_reuses_success():
    repository = PostgresTaskRepository(get_settings())
    ledger = ToolExecutionLedger(get_settings())
    owner = Principal(tenant_id="runtime-ledger-test", user_id=f"user-{uuid4().hex}")
    task = repository.create_task(owner, "skill_execution", {"prompt": "create a ticket"})
    claimed = repository.claim_next("ledger-worker", lease_seconds=30)
    assert claimed is not None

    first = _begin_tool(ledger, task, claimed)
    assert first["decision"] == "EXECUTE"
    assert first["record"]["status"] == "STARTED"
    assert first["record"]["attempt"] == 1

    completed = ledger.complete_call(
        UUID(task["id"]),
        "ledger-worker",
        claimed["fencing_token"],
        tool_call_id="node:create-ticket:call-0",
        outcome="SUCCEEDED",
        result={"issue_key": "OPS-123"},
    )
    assert completed["status"] == "SUCCEEDED"

    replay = _begin_tool(ledger, task, claimed)
    assert replay["decision"] == "CACHED_RESULT"
    assert replay["record"]["result"] == {"issue_key": "OPS-123"}
    assert _tool_ledger_count(task["id"]) == 1


def test_postgres_tool_ledger_unknown_outcome_is_never_reissued():
    repository = PostgresTaskRepository(get_settings())
    ledger = ToolExecutionLedger(get_settings())
    owner = Principal(tenant_id="runtime-ledger-test", user_id=f"user-{uuid4().hex}")
    task = repository.create_task(owner, "skill_execution", {"prompt": "create ticket"})
    claimed = repository.claim_next("ledger-worker", lease_seconds=30)
    assert claimed is not None

    first = _begin_tool(ledger, task, claimed)
    assert first["decision"] == "EXECUTE"
    ledger.complete_call(
        UUID(task["id"]),
        "ledger-worker",
        claimed["fencing_token"],
        tool_call_id="node:create-ticket:call-0",
        outcome="UNKNOWN",
        error={"code": "UPSTREAM_TIMEOUT", "message": "Outcome could not be confirmed"},
    )

    retry = _begin_tool(ledger, task, claimed)
    assert retry["decision"] == "RECONCILIATION_REQUIRED"
    assert retry["record"]["status"] == "UNKNOWN"
    assert _tool_ledger_count(task["id"]) == 1


def test_postgres_interrupted_started_call_becomes_unknown_on_later_attempt():
    repository = PostgresTaskRepository(get_settings())
    ledger = ToolExecutionLedger(get_settings())
    settings = get_settings()
    owner = Principal(tenant_id="runtime-ledger-test", user_id=f"user-{uuid4().hex}")
    task = repository.create_task(owner, "skill_execution", {"prompt": "create ticket"})
    first_lease = repository.claim_next("ledger-worker-a", lease_seconds=30)
    assert first_lease is not None

    first = _begin_tool(ledger, task, first_lease, worker="ledger-worker-a")
    assert first["decision"] == "EXECUTE"

    # Simulate the later lease claim. Automated expiry reclamation is deliberately
    # not enabled yet; this direct update isolates the ledger's older-attempt rule.
    with psycopg.connect(
        host=settings.postgres_host,
        port=settings.postgres_port,
        dbname=settings.postgres_db,
        user=settings.postgres_user,
        password=settings.postgres_password,
    ) as connection:
        connection.execute(
            """
            UPDATE agent_tasks
            SET attempt = attempt + 1,
                fencing_token = fencing_token + 1,
                lease_owner = 'ledger-worker-b',
                lease_expires_at = clock_timestamp() + INTERVAL '30 seconds'
            WHERE id = %s
            """,
            (UUID(task["id"]),),
        )

    second_lease = {
        "fencing_token": first_lease["fencing_token"] + 1,
    }
    next_attempt = _begin_tool(ledger, task, second_lease, worker="ledger-worker-b")
    assert next_attempt["decision"] == "RECONCILIATION_REQUIRED"
    assert next_attempt["record"]["status"] == "UNKNOWN"
    assert next_attempt["record"]["attempt"] == 1
    assert _tool_ledger_count(task["id"]) == 1


def test_postgres_tool_ledger_rejects_reused_call_id_with_different_request():
    repository = PostgresTaskRepository(get_settings())
    ledger = ToolExecutionLedger(get_settings())
    owner = Principal(tenant_id="runtime-ledger-test", user_id=f"user-{uuid4().hex}")
    task = repository.create_task(owner, "skill_execution", {"prompt": "create ticket"})
    claimed = repository.claim_next("ledger-worker", lease_seconds=30)
    assert claimed is not None

    assert _begin_tool(ledger, task, claimed)["decision"] == "EXECUTE"
    with pytest.raises(ToolCallConflict):
        _begin_tool(
            ledger,
            task,
            claimed,
            request={"ticket": "delete", "id": "OPS-123"},
        )
    assert _tool_ledger_count(task["id"]) == 1


def test_postgres_concurrent_tool_begin_authorizes_one_connector_call():
    repository = PostgresTaskRepository(get_settings())
    ledger = ToolExecutionLedger(get_settings())
    owner = Principal(tenant_id="runtime-ledger-test", user_id=f"user-{uuid4().hex}")
    task = repository.create_task(owner, "skill_execution", {"prompt": "create ticket"})
    claimed = repository.claim_next("ledger-worker", lease_seconds=30)
    assert claimed is not None

    with ThreadPoolExecutor(max_workers=4) as pool:
        decisions = list(pool.map(lambda _: _begin_tool(ledger, task, claimed), range(4)))

    assert [item["decision"] for item in decisions].count("EXECUTE") == 1
    assert [item["decision"] for item in decisions].count("RECONCILIATION_REQUIRED") == 3
    assert _tool_ledger_count(task["id"]) == 1


def test_postgres_tool_ledger_rejects_expired_lease_completion():
    repository = PostgresTaskRepository(get_settings())
    ledger = ToolExecutionLedger(get_settings())
    settings = get_settings()
    owner = Principal(tenant_id="runtime-ledger-test", user_id=f"user-{uuid4().hex}")
    task = repository.create_task(owner, "skill_execution", {"prompt": "create ticket"})
    claimed = repository.claim_next("ledger-worker", lease_seconds=30)
    assert claimed is not None
    assert _begin_tool(ledger, task, claimed)["decision"] == "EXECUTE"

    with psycopg.connect(
        host=settings.postgres_host,
        port=settings.postgres_port,
        dbname=settings.postgres_db,
        user=settings.postgres_user,
        password=settings.postgres_password,
    ) as connection:
        connection.execute(
            "UPDATE agent_tasks SET lease_expires_at = clock_timestamp() - INTERVAL '1 second' WHERE id = %s",
            (UUID(task["id"]),),
        )

    with pytest.raises(LeaseLost):
        ledger.complete_call(
            UUID(task["id"]),
            "ledger-worker",
            claimed["fencing_token"],
            tool_call_id="node:create-ticket:call-0",
            outcome="SUCCEEDED",
            result={"issue_key": "OPS-123"},
        )
    assert _tool_ledger_count(task["id"]) == 1


def test_postgres_expired_lease_reclaimed_and_resumed_with_checkpoint():
    repository = PostgresTaskRepository(get_settings())
    settings = get_settings()
    owner = Principal(tenant_id="runtime-recovery-test", user_id=f"user-{uuid4().hex}")
    task = repository.create_task(owner, "skill_execution", {"prompt": "recover"})
    claimed = repository.claim_next("worker-a", lease_seconds=30)
    assert claimed is not None and claimed["attempt"] == 1
    repository.save_checkpoint(
        UUID(task["id"]),
        "worker-a",
        claimed["fencing_token"],
        "agent_state",
        1,
        {"stage": "tool_done"},
    )
    with psycopg.connect(
        host=settings.postgres_host,
        port=settings.postgres_port,
        dbname=settings.postgres_db,
        user=settings.postgres_user,
        password=settings.postgres_password,
    ) as connection:
        connection.execute(
            "UPDATE agent_tasks SET lease_expires_at = clock_timestamp() - INTERVAL '1 second' "
            "WHERE id = %s",
            (task["id"],),
        )
    reclaimed = repository.reclaim_expired_leases()
    assert [item["id"] for item in reclaimed] == [task["id"]]
    assert reclaimed[0]["state"] == TaskStatus.PENDING.value

    resumed = repository.claim_next("worker-b", lease_seconds=30)
    assert resumed is not None
    assert resumed["attempt"] == 2
    assert resumed["fencing_token"] > claimed["fencing_token"]
    checkpoint = repository.get_latest_checkpoint(
        UUID(task["id"]), "worker-b", resumed["fencing_token"]
    )
    assert checkpoint["payload"] == {"stage": "tool_done"}


def test_postgres_unknown_tool_call_reconciliation():
    repository = PostgresTaskRepository(get_settings())
    ledger = ToolExecutionLedger(get_settings())
    owner = Principal(tenant_id="runtime-recovery-test", user_id=f"user-{uuid4().hex}")
    task = repository.create_task(owner, "skill_execution", {"prompt": "reconcile"})
    claimed = repository.claim_next("ledger-worker", lease_seconds=30)
    assert claimed is not None
    ledger.begin_call(
        UUID(task["id"]),
        "ledger-worker",
        claimed["fencing_token"],
        tool_call_id="call-unknown",
        tool_name="echo.run",
        idempotency_key="task:call-unknown",
        side_effect_class="NON_IDEMPOTENT_WRITE",
        idempotency_supported=False,
        request_fingerprint=fingerprint_request({"value": "v"}),
    )
    ledger.complete_call(
        UUID(task["id"]),
        "ledger-worker",
        claimed["fencing_token"],
        tool_call_id="call-unknown",
        outcome="UNKNOWN",
        error={"code": "TIMEOUT"},
    )
    unknown = ledger.list_unknown_calls(
        UUID(task["id"]), "ledger-worker", claimed["fencing_token"]
    )
    assert [item["tool_call_id"] for item in unknown] == ["call-unknown"]
    reconciled = ledger.reconcile_call(
        UUID(task["id"]),
        "ledger-worker",
        claimed["fencing_token"],
        tool_call_id="call-unknown",
        outcome="SUCCEEDED",
        result={"confirmed": True},
        resolution_source="provider_status_api",
    )
    assert reconciled["status"] == "SUCCEEDED"

