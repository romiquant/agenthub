from collections.abc import Iterator
import json
from contextlib import contextmanager
from typing import Any, Protocol
from uuid import UUID

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from app.auth import Principal
from app.config import Settings
from app.memory.policy import contains_credential_like_content
from app.runtime.state import TaskStateMachine, TaskStatus


class TaskNotFound(Exception):
    """Raised when a task is absent or is not owned by the caller."""


class LeaseLost(Exception):
    """Raised when a Worker no longer owns a task lease."""


class CancellationRequested(Exception):
    """Raised when a Worker tries to finish normally after cancellation was requested."""


class TaskRepository(Protocol):
    def create_task(
        self,
        principal: Principal,
        task_type: str,
        task_input: dict[str, Any],
    ) -> dict[str, Any]: ...

    def get_task(self, principal: Principal, task_id: UUID) -> dict[str, Any] | None: ...

    def cancel_task(self, principal: Principal, task_id: UUID) -> dict[str, Any]: ...


class WorkerRepository(Protocol):
    def claim_next(self, worker_id: str, lease_seconds: int) -> dict[str, Any] | None: ...

    def heartbeat(
        self, task_id: UUID, worker_id: str, fencing_token: int, lease_seconds: int
    ) -> dict[str, Any]: ...

    def finish_task(
        self,
        task_id: UUID,
        worker_id: str,
        fencing_token: int,
        target_state: TaskStatus,
        result: dict[str, Any] | None = None,
        error: dict[str, Any] | None = None,
    ) -> dict[str, Any]: ...

    def save_checkpoint(
        self,
        task_id: UUID,
        worker_id: str,
        fencing_token: int,
        checkpoint_type: str,
        schema_version: int,
        payload: dict[str, Any],
    ) -> dict[str, Any]: ...

    def get_latest_checkpoint(
        self, task_id: UUID, worker_id: str, fencing_token: int
    ) -> dict[str, Any] | None: ...

    def reclaim_expired_leases(
        self, *, limit: int = 100, backoff_base_seconds: float = 0.0
    ) -> list[dict[str, Any]]: ...

    def schedule_retry(
        self,
        task_id: UUID,
        worker_id: str,
        fencing_token: int,
        *,
        delay_seconds: float,
        error: dict[str, Any],
    ) -> dict[str, Any]: ...


class PostgresTaskRepository:
    def __init__(self, settings: Settings):
        self._connection_info = {
            "host": settings.postgres_host,
            "port": settings.postgres_port,
            "dbname": settings.postgres_db,
            "user": settings.postgres_user,
            "password": settings.postgres_password,
            "connect_timeout": 5,
            "row_factory": dict_row,
        }

    @contextmanager
    def _connection(self) -> Iterator[psycopg.Connection]:
        with psycopg.connect(**self._connection_info) as connection:
            yield connection

    @staticmethod
    def _serialize(row: dict[str, Any]) -> dict[str, Any]:
        result = dict(row)
        result["id"] = str(result["id"])
        for field in (
            "created_at",
            "updated_at",
            "started_at",
            "finished_at",
            "cancel_requested_at",
            "lease_expires_at",
            "available_at",
        ):
            if result.get(field) is not None:
                result[field] = result[field].isoformat()
        return result

    def create_task(
        self,
        principal: Principal,
        task_type: str,
        task_input: dict[str, Any],
        *,
        max_attempts: int = 3,
    ) -> dict[str, Any]:
        if not 1 <= max_attempts <= 10:
            raise ValueError("max_attempts must be between 1 and 10")
        with self._connection() as connection:
            with connection.transaction():
                row = connection.execute(
                    """
                    INSERT INTO agent_tasks (tenant_id, user_id, task_type, input, max_attempts)
                    VALUES (%s, %s, %s, %s, %s)
                    RETURNING *
                    """,
                    (
                        principal.tenant_id,
                        principal.user_id,
                        task_type,
                        Jsonb(task_input),
                        max_attempts,
                    ),
                ).fetchone()
                connection.execute(
                    """
                    INSERT INTO agent_task_events (
                        task_id, tenant_id, user_id, event_type,
                        from_state, to_state, task_version, payload
                    )
                    VALUES (%s, %s, %s, 'TASK_CREATED', NULL, 'PENDING', 0, %s)
                    """,
                    (
                        row["id"],
                        principal.tenant_id,
                        principal.user_id,
                        Jsonb({"task_type": task_type}),
                    ),
                )
        return self._serialize(row)

    def get_task(self, principal: Principal, task_id: UUID) -> dict[str, Any] | None:
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT *
                FROM agent_tasks
                WHERE id = %s AND tenant_id = %s AND user_id = %s
                """,
                (task_id, principal.tenant_id, principal.user_id),
            ).fetchone()
        return self._serialize(row) if row else None

    def cancel_task(self, principal: Principal, task_id: UUID) -> dict[str, Any]:
        with self._connection() as connection:
            with connection.transaction():
                row = connection.execute(
                    """
                    SELECT *
                    FROM agent_tasks
                    WHERE id = %s AND tenant_id = %s AND user_id = %s
                    FOR UPDATE
                    """,
                    (task_id, principal.tenant_id, principal.user_id),
                ).fetchone()
                if row is None:
                    raise TaskNotFound

                state = TaskStatus(row["state"])
                if state in {TaskStatus.PENDING, TaskStatus.WAITING_APPROVAL}:
                    TaskStateMachine.assert_transition(state, TaskStatus.CANCELLED)
                    updated = connection.execute(
                        """
                        UPDATE agent_tasks
                        SET state = 'CANCELLED',
                            version = version + 1,
                            updated_at = NOW(),
                            finished_at = NOW()
                        WHERE id = %s AND version = %s
                        RETURNING *
                        """,
                        (task_id, row["version"]),
                    ).fetchone()
                    self._insert_event(
                        connection,
                        updated,
                        event_type="TASK_CANCELLED",
                        from_state=state.value,
                        to_state=TaskStatus.CANCELLED.value,
                        payload={},
                    )
                    row = updated
                elif state is TaskStatus.RUNNING and row["cancel_requested_at"] is None:
                    updated = connection.execute(
                        """
                        UPDATE agent_tasks
                        SET cancel_requested_at = NOW(),
                            version = version + 1,
                            updated_at = NOW()
                        WHERE id = %s AND version = %s
                        RETURNING *
                        """,
                        (task_id, row["version"]),
                    ).fetchone()
                    self._insert_event(
                        connection,
                        updated,
                        event_type="CANCEL_REQUESTED",
                        from_state=TaskStatus.RUNNING.value,
                        to_state=TaskStatus.RUNNING.value,
                        payload={"cooperative": True},
                    )
                    row = updated
        return self._serialize(row)

    @staticmethod
    def _validate_worker_id(worker_id: str) -> None:
        if not worker_id or len(worker_id) > 128:
            raise ValueError("worker_id must contain 1 to 128 characters")

    @classmethod
    def _validate_lease_args(cls, worker_id: str, lease_seconds: int) -> None:
        cls._validate_worker_id(worker_id)
        if not 5 <= lease_seconds <= 3600:
            raise ValueError("lease_seconds must be between 5 and 3600")

    def claim_next(self, worker_id: str, lease_seconds: int) -> dict[str, Any] | None:
        self._validate_lease_args(worker_id, lease_seconds)
        # Recover tasks whose Worker disappeared before looking for new work.
        self.reclaim_expired_leases()
        with self._connection() as connection:
            with connection.transaction():
                candidate = connection.execute(
                    """
                    SELECT *
                    FROM agent_tasks
                    WHERE state = 'PENDING' AND cancel_requested_at IS NULL
                      AND available_at <= clock_timestamp()
                    ORDER BY created_at, id
                    FOR UPDATE SKIP LOCKED
                    LIMIT 1
                    """
                ).fetchone()
                if candidate is None:
                    return None

                TaskStateMachine.assert_transition(
                    candidate["state"],
                    TaskStatus.RUNNING,
                )
                claimed = connection.execute(
                    """
                    UPDATE agent_tasks
                    SET state = 'RUNNING',
                        attempt = attempt + 1,
                        version = version + 1,
                        fencing_token = fencing_token + 1,
                        lease_owner = %s,
                        lease_expires_at = clock_timestamp() + (%s * INTERVAL '1 second'),
                        started_at = COALESCE(started_at, NOW()),
                        updated_at = NOW()
                    WHERE id = %s AND state = 'PENDING' AND version = %s
                    RETURNING *
                    """,
                    (worker_id, lease_seconds, candidate["id"], candidate["version"]),
                ).fetchone()
                if claimed is None:
                    # The selected row was locked, so this indicates an invariant violation.
                    raise RuntimeError("Task claim lost its locked row")
                self._insert_event(
                    connection,
                    claimed,
                    event_type="TASK_CLAIMED",
                    from_state=TaskStatus.PENDING.value,
                    to_state=TaskStatus.RUNNING.value,
                    payload={
                        "worker_id": worker_id,
                        "fencing_token": claimed["fencing_token"],
                        "attempt": claimed["attempt"],
                    },
                )
        return self._serialize(claimed)

    def reclaim_expired_leases(
        self, *, limit: int = 100, backoff_base_seconds: float = 0.0
    ) -> list[dict[str, Any]]:
        """Return expired RUNNING tasks to PENDING (or terminal states).

        A task whose cancel was requested becomes CANCELLED; a task that has
        exhausted max_attempts becomes FAILED; otherwise it becomes PENDING
        with an exponential-backoff availability time. Fencing tokens are
        left in place and incremented on the next claim, so the previous
        Worker's writes stay fenced out.
        """
        if not 1 <= limit <= 1000:
            raise ValueError("limit must be between 1 and 1000")
        if backoff_base_seconds < 0:
            raise ValueError("backoff_base_seconds must not be negative")
        reclaimed: list[dict[str, Any]] = []
        with self._connection() as connection:
            with connection.transaction():
                rows = connection.execute(
                    """
                    SELECT * FROM agent_tasks
                    WHERE state = 'RUNNING'
                      AND lease_expires_at <= clock_timestamp()
                    ORDER BY lease_expires_at, id
                    FOR UPDATE SKIP LOCKED
                    LIMIT %s
                    """,
                    (limit,),
                ).fetchall()
                for row in rows:
                    if row["cancel_requested_at"] is not None:
                        target, event = TaskStatus.CANCELLED, "TASK_CANCELLED"
                        error = None
                    elif row["attempt"] >= row.get("max_attempts", 3):
                        target, event = TaskStatus.FAILED, "TASK_FAILED"
                        error = {
                            "code": "MAX_ATTEMPTS_EXCEEDED",
                            "attempt": row["attempt"],
                            "reason": "worker_lease_expired",
                        }
                    else:
                        target, event = TaskStatus.PENDING, "LEASE_EXPIRED_RECLAIMED"
                        error = {
                            "code": "WORKER_LEASE_EXPIRED",
                            "attempt": row["attempt"],
                        }
                    TaskStateMachine.assert_transition(row["state"], target)
                    delay = min(
                        300.0,
                        backoff_base_seconds * (2 ** max(0, row["attempt"] - 1)),
                    )
                    updated = connection.execute(
                        """
                        UPDATE agent_tasks
                        SET state = %s,
                            error = %s,
                            lease_owner = NULL,
                            lease_expires_at = NULL,
                            available_at = clock_timestamp()
                                + (%s * INTERVAL '1 second'),
                            finished_at = CASE WHEN %s IN ('FAILED', 'CANCELLED')
                                THEN NOW() ELSE finished_at END,
                            version = version + 1,
                            updated_at = NOW()
                        WHERE id = %s AND version = %s AND state = 'RUNNING'
                        RETURNING *
                        """,
                        (
                            target.value,
                            Jsonb(error) if error is not None else None,
                            delay,
                            target.value,
                            row["id"],
                            row["version"],
                        ),
                    ).fetchone()
                    if updated is None:
                        continue
                    self._insert_event(
                        connection,
                        updated,
                        event_type=event,
                        from_state=TaskStatus.RUNNING.value,
                        to_state=target.value,
                        payload={
                            "previous_worker_id": row["lease_owner"],
                            "attempt": row["attempt"],
                            "backoff_seconds": delay,
                        },
                    )
                    reclaimed.append(self._serialize(updated))
        return reclaimed

    def schedule_retry(
        self,
        task_id: UUID,
        worker_id: str,
        fencing_token: int,
        *,
        delay_seconds: float,
        error: dict[str, Any],
    ) -> dict[str, Any]:
        """Move a RUNNING task back to PENDING after a retryable failure."""
        self._validate_worker_id(worker_id)
        if fencing_token < 1:
            raise ValueError("fencing_token must be positive")
        if delay_seconds < 0:
            raise ValueError("delay_seconds must not be negative")
        with self._connection() as connection:
            with connection.transaction():
                current = connection.execute(
                    """
                    SELECT *, lease_expires_at > clock_timestamp() AS lease_is_valid
                    FROM agent_tasks WHERE id = %s FOR UPDATE
                    """,
                    (task_id,),
                ).fetchone()
                current = self._require_live_lease(current, worker_id, fencing_token)
                if current["cancel_requested_at"] is not None:
                    raise CancellationRequested
                exhausted = current["attempt"] >= current.get("max_attempts", 3)
                target = TaskStatus.FAILED if exhausted else TaskStatus.PENDING
                TaskStateMachine.assert_transition(current["state"], target)
                updated = connection.execute(
                    """
                    UPDATE agent_tasks
                    SET state = %s,
                        error = %s,
                        lease_owner = NULL,
                        lease_expires_at = NULL,
                        available_at = clock_timestamp()
                            + (%s * INTERVAL '1 second'),
                        finished_at = CASE WHEN %s = 'FAILED'
                            THEN NOW() ELSE finished_at END,
                        version = version + 1,
                        updated_at = NOW()
                    WHERE id = %s AND version = %s AND state = 'RUNNING'
                    RETURNING *
                    """,
                    (
                        target.value,
                        Jsonb(error),
                        0 if exhausted else delay_seconds,
                        target.value,
                        task_id,
                        current["version"],
                    ),
                ).fetchone()
                if updated is None:
                    raise LeaseLost
                self._insert_event(
                    connection,
                    updated,
                    event_type="TASK_FAILED" if exhausted else "TASK_RETRY_SCHEDULED",
                    from_state=TaskStatus.RUNNING.value,
                    to_state=target.value,
                    payload={
                        "worker_id": worker_id,
                        "attempt": current["attempt"],
                        "delay_seconds": 0 if exhausted else delay_seconds,
                    },
                )
        return self._serialize(updated)

    def heartbeat(
        self,
        task_id: UUID,
        worker_id: str,
        fencing_token: int,
        lease_seconds: int,
    ) -> dict[str, Any]:
        self._validate_lease_args(worker_id, lease_seconds)
        if fencing_token < 1:
            raise ValueError("fencing_token must be positive")
        with self._connection() as connection:
            row = connection.execute(
                """
                UPDATE agent_tasks
                SET lease_expires_at = clock_timestamp() + (%s * INTERVAL '1 second'),
                    updated_at = NOW()
                WHERE id = %s
                  AND state = 'RUNNING'
                  AND lease_owner = %s
                  AND fencing_token = %s
                  AND lease_expires_at > clock_timestamp()
                RETURNING *
                """,
                (lease_seconds, task_id, worker_id, fencing_token),
            ).fetchone()
        if row is None:
            raise LeaseLost
        return self._serialize(row)

    @staticmethod
    def _validate_checkpoint(
        checkpoint_type: str,
        schema_version: int,
        payload: dict[str, Any],
    ) -> None:
        if not checkpoint_type or len(checkpoint_type) > 64:
            raise ValueError("checkpoint_type must contain 1 to 64 characters")
        if schema_version < 1:
            raise ValueError("schema_version must be positive")
        if not isinstance(payload, dict):
            raise ValueError("checkpoint payload must be a JSON object")
        try:
            encoded = json.dumps(
                payload,
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise ValueError("checkpoint payload must be valid JSON") from exc
        if len(encoded) > 1_048_576:
            raise ValueError("checkpoint payload must not exceed 1 MiB")

        credential_fields = {
            "api_key",
            "access_token",
            "refresh_token",
            "password",
            "passwd",
            "client_secret",
            "private_key",
            "authorization",
            "secret",
        }

        def inspect(value: Any) -> None:
            if isinstance(value, dict):
                for key, child in value.items():
                    normalized_key = str(key).lower().replace("-", "_")
                    if normalized_key in credential_fields:
                        raise ValueError("checkpoint payload must not contain credential fields")
                    inspect(child)
            elif isinstance(value, list):
                for child in value:
                    inspect(child)
            elif isinstance(value, str) and contains_credential_like_content(value):
                raise ValueError("checkpoint payload contains credential-like content")

        inspect(payload)

    @staticmethod
    def _require_live_lease(
        current: dict[str, Any] | None,
        worker_id: str,
        fencing_token: int,
    ) -> dict[str, Any]:
        if (
            current is None
            or current.get("state") != TaskStatus.RUNNING.value
            or current.get("lease_owner") != worker_id
            or current.get("fencing_token") != fencing_token
            or not current.get("lease_is_valid")
        ):
            raise LeaseLost
        return current

    def save_checkpoint(
        self,
        task_id: UUID,
        worker_id: str,
        fencing_token: int,
        checkpoint_type: str,
        schema_version: int,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        PostgresTaskRepository._validate_worker_id(worker_id)
        if fencing_token < 1:
            raise ValueError("fencing_token must be positive")
        self._validate_checkpoint(checkpoint_type, schema_version, payload)

        with self._connection() as connection:
            with connection.transaction():
                current = connection.execute(
                    """
                    SELECT *, lease_expires_at > clock_timestamp() AS lease_is_valid
                    FROM agent_tasks
                    WHERE id = %s
                    FOR UPDATE
                    """,
                    (task_id,),
                ).fetchone()
                current = self._require_live_lease(current, worker_id, fencing_token)

                next_sequence = connection.execute(
                    """
                    SELECT COALESCE(MAX(sequence), 0) + 1 AS next_sequence
                    FROM agent_task_checkpoints
                    WHERE task_id = %s AND attempt = %s
                    """,
                    (task_id, current["attempt"]),
                ).fetchone()["next_sequence"]

                row = connection.execute(
                    """
                    INSERT INTO agent_task_checkpoints (
                        task_id, tenant_id, user_id, attempt, sequence,
                        worker_id, fencing_token, checkpoint_type,
                        schema_version, payload
                    )
                    SELECT
                        task.id, task.tenant_id, task.user_id, task.attempt,
                        %s, task.lease_owner, task.fencing_token, %s, %s, %s
                    FROM agent_tasks AS task
                    WHERE task.id = %s
                      AND task.state = 'RUNNING'
                      AND task.lease_owner = %s
                      AND task.fencing_token = %s
                      AND task.lease_expires_at > clock_timestamp()
                    RETURNING *
                    """,
                    (
                        next_sequence,
                        checkpoint_type,
                        schema_version,
                        Jsonb(payload),
                        task_id,
                        worker_id,
                        fencing_token,
                    ),
                ).fetchone()
                if row is None:
                    raise LeaseLost
        return self._serialize_checkpoint(row)

    def get_latest_checkpoint(
        self,
        task_id: UUID,
        worker_id: str,
        fencing_token: int,
    ) -> dict[str, Any] | None:
        PostgresTaskRepository._validate_worker_id(worker_id)
        if fencing_token < 1:
            raise ValueError("fencing_token must be positive")

        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT task.id AS live_task_id, checkpoint.*
                FROM agent_tasks AS task
                LEFT JOIN LATERAL (
                    SELECT *
                    FROM agent_task_checkpoints
                    WHERE task_id = task.id
                    ORDER BY attempt DESC, sequence DESC
                    LIMIT 1
                ) AS checkpoint ON TRUE
                WHERE task.id = %s
                  AND task.state = 'RUNNING'
                  AND task.lease_owner = %s
                  AND task.fencing_token = %s
                  AND task.lease_expires_at > clock_timestamp()
                """,
                (task_id, worker_id, fencing_token),
            ).fetchone()
        if row is None:
            raise LeaseLost
        if row["id"] is None:
            return None
        row.pop("live_task_id", None)
        return self._serialize_checkpoint(row)

    @staticmethod
    def _serialize_checkpoint(row: dict[str, Any]) -> dict[str, Any]:
        result = dict(row)
        if result.get("task_id") is not None:
            result["task_id"] = str(result["task_id"])
        if result.get("created_at") is not None:
            result["created_at"] = result["created_at"].isoformat()
        return result

    def finish_task(
        self,
        task_id: UUID,
        worker_id: str,
        fencing_token: int,
        target_state: TaskStatus,
        result: dict[str, Any] | None = None,
        error: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        PostgresTaskRepository._validate_worker_id(worker_id)
        if fencing_token < 1:
            raise ValueError("fencing_token must be positive")
        if target_state not in {
            TaskStatus.SUCCEEDED,
            TaskStatus.FAILED,
            TaskStatus.CANCELLED,
        }:
            raise ValueError("Worker can finish only with SUCCEEDED, FAILED or CANCELLED")

        with self._connection() as connection:
            with connection.transaction():
                current = connection.execute(
                    """
                    SELECT *, lease_expires_at > clock_timestamp() AS lease_is_valid
                    FROM agent_tasks
                    WHERE id = %s
                    FOR UPDATE
                    """,
                    (task_id,),
                ).fetchone()
                if current is None:
                    raise LeaseLost
                if (
                    current["state"] != TaskStatus.RUNNING.value
                    or current["lease_owner"] != worker_id
                    or current["fencing_token"] != fencing_token
                    or not current["lease_is_valid"]
                ):
                    raise LeaseLost

                if target_state is TaskStatus.CANCELLED:
                    if current["cancel_requested_at"] is None:
                        raise ValueError("Worker cannot cancel a task without a cancel request")
                elif current["cancel_requested_at"] is not None:
                    raise CancellationRequested

                TaskStateMachine.assert_transition(current["state"], target_state)
                updated = connection.execute(
                    """
                    UPDATE agent_tasks
                    SET state = %s,
                        result = %s,
                        error = %s,
                        lease_owner = NULL,
                        lease_expires_at = NULL,
                        version = version + 1,
                        updated_at = NOW(),
                        finished_at = NOW()
                    WHERE id = %s
                      AND state = 'RUNNING'
                      AND lease_owner = %s
                      AND fencing_token = %s
                      AND lease_expires_at > NOW()
                    RETURNING *
                    """,
                    (
                        target_state.value,
                        Jsonb(result) if result is not None else None,
                        Jsonb(error) if error is not None else None,
                        task_id,
                        worker_id,
                        fencing_token,
                    ),
                ).fetchone()
                if updated is None:
                    raise LeaseLost

                event_type = {
                    TaskStatus.SUCCEEDED: "TASK_SUCCEEDED",
                    TaskStatus.FAILED: "TASK_FAILED",
                    TaskStatus.CANCELLED: "TASK_CANCELLED",
                }[target_state]
                self._insert_event(
                    connection,
                    updated,
                    event_type=event_type,
                    from_state=TaskStatus.RUNNING.value,
                    to_state=target_state.value,
                    payload={
                        "worker_id": worker_id,
                        "fencing_token": fencing_token,
                    },
                )
        return self._serialize(updated)

    @staticmethod
    def _insert_event(
        connection: psycopg.Connection,
        row: dict[str, Any],
        *,
        event_type: str,
        from_state: str | None,
        to_state: str,
        payload: dict[str, Any],
    ) -> None:
        connection.execute(
            """
            INSERT INTO agent_task_events (
                task_id, tenant_id, user_id, event_type,
                from_state, to_state, task_version, payload
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                row["id"],
                row["tenant_id"],
                row["user_id"],
                event_type,
                from_state,
                to_state,
                row["version"],
                Jsonb(payload),
            ),
        )


    # -- observability / audit (tenant-scoped, read-only) ----------------
    def list_checkpoints(
        self, tenant_id: str, task_id: UUID, limit: int = 200
    ) -> list[dict[str, Any]] | None:
        """Checkpoint history for one task; None when the task is not in
        this tenant (cross-tenant reads look like not-found)."""
        with self._connection() as connection:
            task = connection.execute(
                "SELECT id FROM agent_tasks WHERE id=%s AND tenant_id=%s",
                (task_id, tenant_id),
            ).fetchone()
            if task is None:
                return None
            rows = connection.execute(
                """
                SELECT * FROM agent_task_checkpoints
                WHERE task_id=%s AND tenant_id=%s
                ORDER BY attempt, sequence LIMIT %s
                """,
                (task_id, tenant_id, limit),
            ).fetchall()
        return [self._serialize_checkpoint(row) for row in rows]

    def task_summary(self, tenant_id: str) -> dict[str, Any]:
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    COUNT(*) FILTER (WHERE state='SUCCEEDED') AS succeeded,
                    COUNT(*) FILTER (WHERE state='FAILED') AS failed,
                    COUNT(*) FILTER (WHERE state='CANCELLED') AS cancelled,
                    AVG((result->>'turns')::float)
                        FILTER (WHERE result ? 'turns') AS avg_turns,
                    COALESCE(SUM(jsonb_array_length(
                        COALESCE(result->'denied_tool_calls', '[]'::jsonb)
                    )), 0) AS denied_tool_calls
                FROM agent_tasks WHERE tenant_id=%s
                """,
                (tenant_id,),
            ).fetchone()
        return dict(row)


class InMemoryTaskRepository:
    """Thread-safe in-memory task repository for unit and API tests."""

    def __init__(self):
        from threading import RLock

        from uuid import uuid4
        from datetime import datetime, timezone

        self._lock = RLock()
        self._uuid4 = uuid4
        self._datetime = datetime
        self._timezone = timezone
        self._rows: dict[tuple[str, str, UUID], dict[str, Any]] = {}
        self.events: list[dict[str, Any]] = []
        self.checkpoints: dict[UUID, list[dict[str, Any]]] = {}
        self._next_checkpoint_id = 1

    def create_task(
        self,
        principal: Principal,
        task_type: str,
        task_input: dict[str, Any],
        *,
        max_attempts: int = 3,
    ) -> dict[str, Any]:
        if not 1 <= max_attempts <= 10:
            raise ValueError("max_attempts must be between 1 and 10")
        with self._lock:
            task_id = self._uuid4()
            now = self._datetime.now(self._timezone.utc).isoformat()
            row = {
                "id": str(task_id),
                "tenant_id": principal.tenant_id,
                "user_id": principal.user_id,
                "task_type": task_type,
                "input": task_input,
                "state": TaskStatus.PENDING.value,
                "result": None,
                "error": None,
                "version": 0,
                "attempt": 0,
                "cancel_requested_at": None,
                "created_at": now,
                "updated_at": now,
                "started_at": None,
                "finished_at": None,
                "lease_owner": None,
                "lease_expires_at": None,
                "fencing_token": 0,
                "max_attempts": max_attempts,
                "available_at": now,
            }
            self._rows[(principal.tenant_id, principal.user_id, task_id)] = row
            self.events.append(
                {
                    "task_id": str(task_id),
                    "event_type": "TASK_CREATED",
                    "from_state": None,
                    "to_state": TaskStatus.PENDING.value,
                    "task_version": 0,
                }
            )
            return dict(row)

    def get_task(self, principal: Principal, task_id: UUID) -> dict[str, Any] | None:
        with self._lock:
            row = self._rows.get((principal.tenant_id, principal.user_id, task_id))
            return dict(row) if row else None

    def claim_next(self, worker_id: str, lease_seconds: int) -> dict[str, Any] | None:
        PostgresTaskRepository._validate_lease_args(worker_id, lease_seconds)
        from datetime import timedelta

        self.reclaim_expired_leases()
        with self._lock:
            now = self._datetime.now(self._timezone.utc)
            pending = [
                row
                for row in self._rows.values()
                if row["state"] == TaskStatus.PENDING.value
                and row["cancel_requested_at"] is None
                and self._datetime.fromisoformat(row.get("available_at") or row["created_at"])
                <= now
            ]
            if not pending:
                return None
            row = min(pending, key=lambda item: (item["created_at"], item["id"]))
            TaskStateMachine.assert_transition(row["state"], TaskStatus.RUNNING)
            now = self._datetime.now(self._timezone.utc)
            row["state"] = TaskStatus.RUNNING.value
            row["attempt"] += 1
            row["version"] += 1
            row["fencing_token"] = row.get("fencing_token", 0) + 1
            row["lease_owner"] = worker_id
            row["lease_expires_at"] = (now + timedelta(seconds=lease_seconds)).isoformat()
            row["started_at"] = row["started_at"] or now.isoformat()
            row["updated_at"] = now.isoformat()
            self.events.append(
                {
                    "task_id": row["id"],
                    "event_type": "TASK_CLAIMED",
                    "from_state": TaskStatus.PENDING.value,
                    "to_state": TaskStatus.RUNNING.value,
                    "task_version": row["version"],
                    "worker_id": worker_id,
                    "fencing_token": row["fencing_token"],
                }
            )
            return dict(row)

    def _validate_memory_lease(
        self,
        row: dict[str, Any] | None,
        worker_id: str,
        fencing_token: int,
    ) -> dict[str, Any]:
        if row is None:
            raise LeaseLost
        expires_at = self._datetime.fromisoformat(row["lease_expires_at"])
        if (
            row["state"] != TaskStatus.RUNNING.value
            or row["lease_owner"] != worker_id
            or row["fencing_token"] != fencing_token
            or expires_at <= self._datetime.now(self._timezone.utc)
        ):
            raise LeaseLost
        return row

    def heartbeat(
        self,
        task_id: UUID,
        worker_id: str,
        fencing_token: int,
        lease_seconds: int,
    ) -> dict[str, Any]:
        PostgresTaskRepository._validate_lease_args(worker_id, lease_seconds)
        if fencing_token < 1:
            raise ValueError("fencing_token must be positive")
        from datetime import timedelta

        with self._lock:
            key = next((key for key in self._rows if key[2] == task_id), None)
            row = self._rows.get(key) if key else None
            self._validate_memory_lease(row, worker_id, fencing_token)
            now = self._datetime.now(self._timezone.utc)
            row["lease_expires_at"] = (now + timedelta(seconds=lease_seconds)).isoformat()
            row["updated_at"] = now.isoformat()
            return dict(row)

    def finish_task(
        self,
        task_id: UUID,
        worker_id: str,
        fencing_token: int,
        target_state: TaskStatus,
        result: dict[str, Any] | None = None,
        error: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if fencing_token < 1:
            raise ValueError("fencing_token must be positive")
        if target_state not in {
            TaskStatus.SUCCEEDED,
            TaskStatus.FAILED,
            TaskStatus.CANCELLED,
        }:
            raise ValueError("Worker can finish only with SUCCEEDED, FAILED or CANCELLED")
        with self._lock:
            key = next((key for key in self._rows if key[2] == task_id), None)
            row = self._rows.get(key) if key else None
            self._validate_memory_lease(row, worker_id, fencing_token)
            if target_state is TaskStatus.CANCELLED:
                if row["cancel_requested_at"] is None:
                    raise ValueError("Worker cannot cancel a task without a cancel request")
            elif row["cancel_requested_at"] is not None:
                raise CancellationRequested

            TaskStateMachine.assert_transition(row["state"], target_state)
            now = self._datetime.now(self._timezone.utc).isoformat()
            row["state"] = target_state.value
            row["result"] = result
            row["error"] = error
            row["lease_owner"] = None
            row["lease_expires_at"] = None
            row["version"] += 1
            row["updated_at"] = now
            row["finished_at"] = now
            self.events.append(
                {
                    "task_id": row["id"],
                    "event_type": f"TASK_{target_state.value}",
                    "from_state": TaskStatus.RUNNING.value,
                    "to_state": target_state.value,
                    "task_version": row["version"],
                    "worker_id": worker_id,
                    "fencing_token": fencing_token,
                }
            )
            return dict(row)

    def save_checkpoint(
        self,
        task_id: UUID,
        worker_id: str,
        fencing_token: int,
        checkpoint_type: str,
        schema_version: int,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        PostgresTaskRepository._validate_worker_id(worker_id)
        if fencing_token < 1:
            raise ValueError("fencing_token must be positive")
        PostgresTaskRepository._validate_checkpoint(checkpoint_type, schema_version, payload)

        with self._lock:
            key = next((key for key in self._rows if key[2] == task_id), None)
            row = self._rows.get(key) if key else None
            self._validate_memory_lease(row, worker_id, fencing_token)
            current_attempt = row["attempt"]
            existing = self.checkpoints.get(task_id, [])
            sequence = max(
                (item["sequence"] for item in existing if item["attempt"] == current_attempt),
                default=0,
            ) + 1
            checkpoint = {
                "id": self._next_checkpoint_id,
                "task_id": str(task_id),
                "tenant_id": row["tenant_id"],
                "user_id": row["user_id"],
                "attempt": current_attempt,
                "sequence": sequence,
                "worker_id": worker_id,
                "fencing_token": fencing_token,
                "checkpoint_type": checkpoint_type,
                "schema_version": schema_version,
                "payload": payload,
                "created_at": self._datetime.now(self._timezone.utc).isoformat(),
            }
            self._next_checkpoint_id += 1
            self.checkpoints.setdefault(task_id, []).append(checkpoint)
            return dict(checkpoint)

    def get_latest_checkpoint(
        self,
        task_id: UUID,
        worker_id: str,
        fencing_token: int,
    ) -> dict[str, Any] | None:
        PostgresTaskRepository._validate_worker_id(worker_id)
        if fencing_token < 1:
            raise ValueError("fencing_token must be positive")
        with self._lock:
            key = next((key for key in self._rows if key[2] == task_id), None)
            row = self._rows.get(key) if key else None
            self._validate_memory_lease(row, worker_id, fencing_token)
            checkpoints = self.checkpoints.get(task_id, [])
            if not checkpoints:
                return None
            latest = max(checkpoints, key=lambda item: (item["attempt"], item["sequence"]))
            return dict(latest)

    def cancel_task(self, principal: Principal, task_id: UUID) -> dict[str, Any]:
        with self._lock:
            key = (principal.tenant_id, principal.user_id, task_id)
            row = self._rows.get(key)
            if row is None:
                raise TaskNotFound

            state = TaskStatus(row["state"])
            if state in {TaskStatus.PENDING, TaskStatus.WAITING_APPROVAL}:
                TaskStateMachine.assert_transition(state, TaskStatus.CANCELLED)
                row["state"] = TaskStatus.CANCELLED.value
                row["version"] += 1
                row["updated_at"] = self._datetime.now(self._timezone.utc).isoformat()
                row["finished_at"] = row["updated_at"]
                event_type = "TASK_CANCELLED"
                to_state = TaskStatus.CANCELLED.value
            elif state is TaskStatus.RUNNING and row["cancel_requested_at"] is None:
                row["cancel_requested_at"] = self._datetime.now(self._timezone.utc).isoformat()
                row["version"] += 1
                row["updated_at"] = row["cancel_requested_at"]
                event_type = "CANCEL_REQUESTED"
                to_state = TaskStatus.RUNNING.value
            else:
                return dict(row)

            self.events.append(
                {
                    "task_id": str(task_id),
                    "event_type": event_type,
                    "from_state": state.value,
                    "to_state": to_state,
                    "task_version": row["version"],
                }
            )
            return dict(row)

    def reclaim_expired_leases(
        self, *, limit: int = 100, backoff_base_seconds: float = 0.0
    ) -> list[dict[str, Any]]:
        if not 1 <= limit <= 1000:
            raise ValueError("limit must be between 1 and 1000")
        if backoff_base_seconds < 0:
            raise ValueError("backoff_base_seconds must not be negative")
        from datetime import timedelta

        reclaimed: list[dict[str, Any]] = []
        with self._lock:
            now = self._datetime.now(self._timezone.utc)
            expired = [
                row
                for row in self._rows.values()
                if row["state"] == TaskStatus.RUNNING.value
                and row["lease_expires_at"] is not None
                and self._datetime.fromisoformat(row["lease_expires_at"]) <= now
            ]
            expired.sort(key=lambda item: (item["lease_expires_at"], item["id"]))
            for row in expired[:limit]:
                previous_worker = row["lease_owner"]
                if row["cancel_requested_at"] is not None:
                    target, event, error = TaskStatus.CANCELLED, "TASK_CANCELLED", None
                elif row["attempt"] >= row.get("max_attempts", 3):
                    target, event = TaskStatus.FAILED, "TASK_FAILED"
                    error = {
                        "code": "MAX_ATTEMPTS_EXCEEDED",
                        "attempt": row["attempt"],
                        "reason": "worker_lease_expired",
                    }
                else:
                    target, event = TaskStatus.PENDING, "LEASE_EXPIRED_RECLAIMED"
                    error = {"code": "WORKER_LEASE_EXPIRED", "attempt": row["attempt"]}
                TaskStateMachine.assert_transition(row["state"], target)
                delay = min(300.0, backoff_base_seconds * (2 ** max(0, row["attempt"] - 1)))
                row["state"] = target.value
                row["error"] = error
                row["lease_owner"] = None
                row["lease_expires_at"] = None
                row["available_at"] = (now + timedelta(seconds=delay)).isoformat()
                row["version"] += 1
                row["updated_at"] = now.isoformat()
                if target in {TaskStatus.FAILED, TaskStatus.CANCELLED}:
                    row["finished_at"] = now.isoformat()
                self.events.append(
                    {
                        "task_id": row["id"],
                        "event_type": event,
                        "from_state": TaskStatus.RUNNING.value,
                        "to_state": target.value,
                        "task_version": row["version"],
                        "previous_worker_id": previous_worker,
                        "attempt": row["attempt"],
                        "backoff_seconds": delay,
                    }
                )
                reclaimed.append(dict(row))
        return reclaimed

    def schedule_retry(
        self,
        task_id: UUID,
        worker_id: str,
        fencing_token: int,
        *,
        delay_seconds: float,
        error: dict[str, Any],
    ) -> dict[str, Any]:
        if fencing_token < 1:
            raise ValueError("fencing_token must be positive")
        if delay_seconds < 0:
            raise ValueError("delay_seconds must not be negative")
        from datetime import timedelta

        with self._lock:
            key = next((key for key in self._rows if key[2] == task_id), None)
            row = self._rows.get(key) if key else None
            self._validate_memory_lease(row, worker_id, fencing_token)
            if row["cancel_requested_at"] is not None:
                raise CancellationRequested
            exhausted = row["attempt"] >= row.get("max_attempts", 3)
            target = TaskStatus.FAILED if exhausted else TaskStatus.PENDING
            TaskStateMachine.assert_transition(row["state"], target)
            now = self._datetime.now(self._timezone.utc)
            row["state"] = target.value
            row["error"] = error
            row["lease_owner"] = None
            row["lease_expires_at"] = None
            row["available_at"] = (
                now + timedelta(seconds=0 if exhausted else delay_seconds)
            ).isoformat()
            row["version"] += 1
            row["updated_at"] = now.isoformat()
            if exhausted:
                row["finished_at"] = now.isoformat()
            self.events.append(
                {
                    "task_id": row["id"],
                    "event_type": "TASK_FAILED" if exhausted else "TASK_RETRY_SCHEDULED",
                    "from_state": TaskStatus.RUNNING.value,
                    "to_state": target.value,
                    "task_version": row["version"],
                    "worker_id": worker_id,
                    "attempt": row["attempt"],
                    "delay_seconds": 0 if exhausted else delay_seconds,
                }
            )
            return dict(row)


    # -- observability / audit (tenant-scoped, read-only) ----------------
    def list_checkpoints(
        self, tenant_id: str, task_id: UUID, limit: int = 200
    ) -> list[dict[str, Any]] | None:
        with self._lock:
            exists = any(
                key[0] == tenant_id and key[2] == task_id for key in self._rows
            )
            if not exists:
                return None
            rows = [
                dict(item)
                for item in self.checkpoints.get(task_id, [])
                if item["tenant_id"] == tenant_id
            ]
            rows.sort(key=lambda r: (r["attempt"], r["sequence"]))
            return rows[:limit]

    def task_summary(self, tenant_id: str) -> dict[str, Any]:
        with self._lock:
            rows = [
                row for (tenant, _user, _id), row in self._rows.items()
                if tenant == tenant_id
            ]
            turns = [
                float(row["result"]["turns"])
                for row in rows
                if isinstance(row.get("result"), dict)
                and row["result"].get("turns") is not None
            ]
            return {
                "total": len(rows),
                "succeeded": sum(r["state"] == "SUCCEEDED" for r in rows),
                "failed": sum(r["state"] == "FAILED" for r in rows),
                "cancelled": sum(r["state"] == "CANCELLED" for r in rows),
                "avg_turns": (sum(turns) / len(turns)) if turns else None,
                "denied_tool_calls": sum(
                    len((row.get("result") or {}).get("denied_tool_calls") or [])
                    for row in rows
                ),
            }
