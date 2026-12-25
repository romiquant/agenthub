from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Protocol
from uuid import UUID

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from app.auth import Principal
from app.config import Settings
from app.runtime.state import TaskStateMachine, TaskStatus


class TaskNotFound(Exception):
    """Raised when a task is absent or is not owned by the caller."""


class TaskRepository(Protocol):
    def create_task(
        self,
        principal: Principal,
        task_type: str,
        task_input: dict[str, Any],
    ) -> dict[str, Any]: ...

    def get_task(self, principal: Principal, task_id: UUID) -> dict[str, Any] | None: ...

    def cancel_task(self, principal: Principal, task_id: UUID) -> dict[str, Any]: ...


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
        ):
            if result.get(field) is not None:
                result[field] = result[field].isoformat()
        return result

    def create_task(
        self,
        principal: Principal,
        task_type: str,
        task_input: dict[str, Any],
    ) -> dict[str, Any]:
        with self._connection() as connection:
            with connection.transaction():
                row = connection.execute(
                    """
                    INSERT INTO agent_tasks (tenant_id, user_id, task_type, input)
                    VALUES (%s, %s, %s, %s)
                    RETURNING *
                    """,
                    (principal.tenant_id, principal.user_id, task_type, Jsonb(task_input)),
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


class MemoryTaskRepository:
    """A small in-memory implementation for unit/API tests."""

    def __init__(self):
        self._rows: dict[tuple[str, str, UUID], dict[str, Any]] = {}
