import hashlib
import json
import re
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Literal
from uuid import UUID

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from app.config import Settings
from app.memory.policy import contains_credential_like_content
from app.runtime.repository import LeaseLost


SideEffectClass = Literal["READ_ONLY", "IDEMPOTENT_WRITE", "NON_IDEMPOTENT_WRITE"]
ToolOutcome = Literal["SUCCEEDED", "FAILED", "UNKNOWN"]

_SIDE_EFFECT_CLASSES = {"READ_ONLY", "IDEMPOTENT_WRITE", "NON_IDEMPOTENT_WRITE"}
_OUTCOMES = {"SUCCEEDED", "FAILED", "UNKNOWN"}
_FINGERPRINT_RE = re.compile(r"^[0-9a-f]{64}$")


class ToolCallConflict(Exception):
    """Raised when a stable tool_call_id is reused for different call semantics."""


class ToolCallNotFound(Exception):
    """Raised when the requested tool execution ledger record does not exist."""


def fingerprint_request(payload: dict[str, Any]) -> str:
    """Return a stable SHA-256 fingerprint without persisting raw request arguments."""
    if not isinstance(payload, dict):
        raise ValueError("tool request must be a JSON object")
    try:
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError("tool request must be valid JSON") from exc
    return hashlib.sha256(encoded).hexdigest()



class ToolLedgerProtocol:
    """Structural contract implemented by PostgreSQL and in-memory ledgers."""

    def begin_call(self, task_id, worker_id, fencing_token, **kwargs):  # noqa: ANN001
        raise NotImplementedError

    def complete_call(self, task_id, worker_id, fencing_token, **kwargs):  # noqa: ANN001
        raise NotImplementedError

    def reconcile_call(self, task_id, worker_id, fencing_token, **kwargs):  # noqa: ANN001
        raise NotImplementedError

    def list_unknown_calls(self, task_id, worker_id, fencing_token):  # noqa: ANN001
        raise NotImplementedError


def _validate_persisted_payload(
    label: str,
    payload: dict[str, Any] | None,
) -> None:
    if payload is None:
        return
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must be a JSON object")
    try:
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be valid JSON") from exc
    if len(encoded) > 1_048_576:
        raise ValueError(f"{label} must not exceed 1 MiB")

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
                    raise ValueError(f"{label} must not contain credential fields")
                inspect(child)
        elif isinstance(value, list):
            for child in value:
                inspect(child)
        elif isinstance(value, str) and contains_credential_like_content(value):
            raise ValueError(f"{label} contains credential-like content")

    inspect(payload)


class ToolExecutionLedger:
    """PostgreSQL-backed write-ahead ledger for side-effecting Connector calls."""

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
    def _validate_identity(worker_id: str, fencing_token: int) -> None:
        if not worker_id or len(worker_id) > 128:
            raise ValueError("worker_id must contain 1 to 128 characters")
        if fencing_token < 1:
            raise ValueError("fencing_token must be positive")

    @staticmethod
    def _validate_call(
        *,
        tool_call_id: str,
        tool_name: str,
        idempotency_key: str,
        side_effect_class: str,
        request_fingerprint: str,
    ) -> None:
        if not tool_call_id or len(tool_call_id) > 256:
            raise ValueError("tool_call_id must contain 1 to 256 characters")
        if not tool_name or len(tool_name) > 256:
            raise ValueError("tool_name must contain 1 to 256 characters")
        if not idempotency_key or len(idempotency_key) > 512:
            raise ValueError("idempotency_key must contain 1 to 512 characters")
        if side_effect_class not in _SIDE_EFFECT_CLASSES:
            raise ValueError("invalid side_effect_class")
        if not _FINGERPRINT_RE.fullmatch(request_fingerprint):
            raise ValueError("request_fingerprint must be a lowercase SHA-256 hex digest")

    @staticmethod
    def _require_live_task_lease(
        task: dict[str, Any] | None,
        worker_id: str,
        fencing_token: int,
    ) -> dict[str, Any]:
        if (
            task is None
            or task.get("state") != "RUNNING"
            or task.get("lease_owner") != worker_id
            or task.get("fencing_token") != fencing_token
            or not task.get("lease_is_valid")
        ):
            raise LeaseLost
        return task

    @staticmethod
    def _serialize(row: dict[str, Any]) -> dict[str, Any]:
        result = dict(row)
        result["id"] = str(result["id"])
        result["task_id"] = str(result["task_id"])
        for field in ("started_at", "updated_at", "finished_at"):
            if result.get(field) is not None:
                result[field] = result[field].isoformat()
        return result

    def begin_call(
        self,
        task_id: UUID,
        worker_id: str,
        fencing_token: int,
        *,
        tool_call_id: str,
        tool_name: str,
        idempotency_key: str,
        side_effect_class: SideEffectClass,
        idempotency_supported: bool,
        request_fingerprint: str,
    ) -> dict[str, Any]:
        """Persist STARTED before the connector call; only EXECUTE authorizes dispatch."""
        self._validate_identity(worker_id, fencing_token)
        self._validate_call(
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            idempotency_key=idempotency_key,
            side_effect_class=side_effect_class,
            request_fingerprint=request_fingerprint,
        )

        with self._connection() as connection:
            with connection.transaction():
                task = connection.execute(
                    """
                    SELECT *, lease_expires_at > clock_timestamp() AS lease_is_valid
                    FROM agent_tasks
                    WHERE id = %s
                    FOR UPDATE
                    """,
                    (task_id,),
                ).fetchone()
                task = self._require_live_task_lease(task, worker_id, fencing_token)

                row = connection.execute(
                    """
                    SELECT *
                    FROM agent_tool_executions
                    WHERE task_id = %s AND tool_call_id = %s
                    FOR UPDATE
                    """,
                    (task_id, tool_call_id),
                ).fetchone()

                if row is None:
                    same_key = connection.execute(
                        """
                        SELECT tool_call_id
                        FROM agent_tool_executions
                        WHERE task_id = %s AND idempotency_key = %s
                        """,
                        (task_id, idempotency_key),
                    ).fetchone()
                    if same_key is not None:
                        raise ToolCallConflict("idempotency_key is already assigned to another tool_call_id")

                    row = connection.execute(
                        """
                        INSERT INTO agent_tool_executions (
                            task_id, tenant_id, user_id, tool_call_id, tool_name,
                            idempotency_key, side_effect_class, idempotency_supported,
                            request_fingerprint, status, attempt, worker_id, fencing_token
                        )
                        SELECT
                            task.id, task.tenant_id, task.user_id, %s, %s,
                            %s, %s, %s, %s, 'STARTED', task.attempt, %s, %s
                        FROM agent_tasks AS task
                        WHERE task.id = %s
                          AND task.state = 'RUNNING'
                          AND task.lease_owner = %s
                          AND task.fencing_token = %s
                          AND task.lease_expires_at > clock_timestamp()
                        RETURNING *
                        """,
                        (
                            tool_call_id,
                            tool_name,
                            idempotency_key,
                            side_effect_class,
                            idempotency_supported,
                            request_fingerprint,
                            worker_id,
                            fencing_token,
                            task_id,
                            worker_id,
                            fencing_token,
                        ),
                    ).fetchone()
                    if row is None:
                        raise LeaseLost
                    return {"decision": "EXECUTE", "record": self._serialize(row)}

                expected = {
                    "tool_name": tool_name,
                    "idempotency_key": idempotency_key,
                    "side_effect_class": side_effect_class,
                    "idempotency_supported": idempotency_supported,
                    "request_fingerprint": request_fingerprint,
                }
                if any(row.get(key) != value for key, value in expected.items()):
                    raise ToolCallConflict(
                        "tool_call_id was reused with different call metadata or request payload"
                    )

                if row["status"] == "SUCCEEDED":
                    return {
                        "decision": "CACHED_RESULT",
                        "record": self._serialize(row),
                    }

                if row["status"] == "STARTED" and row["attempt"] < task["attempt"]:
                    row = connection.execute(
                        """
                        UPDATE agent_tool_executions
                        SET status = 'UNKNOWN',
                            error = %s,
                            updated_at = clock_timestamp(),
                            finished_at = clock_timestamp()
                        WHERE id = %s AND status = 'STARTED'
                        RETURNING *
                        """,
                        (
                            Jsonb(
                                {
                                    "code": "PREVIOUS_ATTEMPT_LOST",
                                    "message": "Previous Worker attempt ended without a durable tool outcome",
                                }
                            ),
                            row["id"],
                        ),
                    ).fetchone()

                # STARTED in this attempt, FAILED, or UNKNOWN must be reconciled;
                # this method never retries a side effect automatically.
                return {
                    "decision": "RECONCILIATION_REQUIRED",
                    "record": self._serialize(row),
                }

    def list_unknown_calls(
        self, task_id: UUID, worker_id: str, fencing_token: int
    ) -> list[dict[str, Any]]:
        """List UNKNOWN / interrupted calls awaiting reconciliation for a task."""
        self._validate_identity(worker_id, fencing_token)
        with self._connection() as connection:
            task = connection.execute(
                """
                SELECT *, lease_expires_at > clock_timestamp() AS lease_is_valid
                FROM agent_tasks WHERE id = %s
                """,
                (task_id,),
            ).fetchone()
            self._require_live_task_lease(task, worker_id, fencing_token)
            rows = connection.execute(
                """
                SELECT * FROM agent_tool_executions
                WHERE task_id = %s
                  AND (status = 'UNKNOWN'
                       OR (status = 'STARTED' AND attempt < %s))
                ORDER BY started_at, tool_call_id
                """,
                (task_id, task["attempt"]),
            ).fetchall()
        return [self._serialize(row) for row in rows]

    def reconcile_call(
        self,
        task_id: UUID,
        worker_id: str,
        fencing_token: int,
        *,
        tool_call_id: str,
        outcome: Literal["SUCCEEDED", "FAILED"],
        result: dict[str, Any] | None = None,
        error: dict[str, Any] | None = None,
        resolution_source: str = "external_reconciliation",
    ) -> dict[str, Any]:
        """Resolve an UNKNOWN/interrupted call from an external source of truth.

        This is the only path that may move UNKNOWN to a terminal outcome;
        automatic re-execution stays forbidden. The resolution source is
        recorded for audit.
        """
        self._validate_identity(worker_id, fencing_token)
        if outcome not in {"SUCCEEDED", "FAILED"}:
            raise ValueError("reconciliation outcome must be SUCCEEDED or FAILED")
        _validate_persisted_payload("result", result)
        _validate_persisted_payload("error", error)
        audit = {"reconciled_via": resolution_source[:128]}
        with self._connection() as connection:
            with connection.transaction():
                task = connection.execute(
                    """
                    SELECT *, lease_expires_at > clock_timestamp() AS lease_is_valid
                    FROM agent_tasks WHERE id = %s FOR UPDATE
                    """,
                    (task_id,),
                ).fetchone()
                task = self._require_live_task_lease(task, worker_id, fencing_token)
                record = connection.execute(
                    """
                    SELECT * FROM agent_tool_executions
                    WHERE task_id = %s AND tool_call_id = %s FOR UPDATE
                    """,
                    (task_id, tool_call_id),
                ).fetchone()
                if record is None:
                    raise ToolCallNotFound
                reconcilable = record["status"] == "UNKNOWN" or (
                    record["status"] == "STARTED" and record["attempt"] < task["attempt"]
                )
                if not reconcilable:
                    raise ToolCallConflict(
                        "only UNKNOWN or interrupted calls can be reconciled"
                    )
                merged_error = {**(error or {}), **audit} if outcome == "FAILED" else None
                merged_result = (
                    {**(result or {}), "_reconciliation": audit}
                    if outcome == "SUCCEEDED"
                    else None
                )
                updated = connection.execute(
                    """
                    UPDATE agent_tool_executions
                    SET status = %s, result = %s, error = %s,
                        updated_at = clock_timestamp(),
                        finished_at = clock_timestamp()
                    WHERE id = %s AND status IN ('UNKNOWN', 'STARTED')
                    RETURNING *
                    """,
                    (
                        outcome,
                        Jsonb(merged_result) if merged_result is not None else None,
                        Jsonb(merged_error) if merged_error is not None else None,
                        record["id"],
                    ),
                ).fetchone()
                if updated is None:
                    raise ToolCallConflict("tool call changed during reconciliation")
        return self._serialize(updated)


    def complete_call(
        self,
        task_id: UUID,
        worker_id: str,
        fencing_token: int,
        *,
        tool_call_id: str,
        outcome: ToolOutcome,
        result: dict[str, Any] | None = None,
        error: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Persist a connector outcome only while the originating Worker still owns the lease."""
        self._validate_identity(worker_id, fencing_token)
        if not tool_call_id or len(tool_call_id) > 256:
            raise ValueError("tool_call_id must contain 1 to 256 characters")
        if outcome not in _OUTCOMES:
            raise ValueError("outcome must be SUCCEEDED, FAILED, or UNKNOWN")
        _validate_persisted_payload("result", result)
        _validate_persisted_payload("error", error)

        with self._connection() as connection:
            with connection.transaction():
                task = connection.execute(
                    """
                    SELECT *, lease_expires_at > clock_timestamp() AS lease_is_valid
                    FROM agent_tasks
                    WHERE id = %s
                    FOR UPDATE
                    """,
                    (task_id,),
                ).fetchone()
                self._require_live_task_lease(task, worker_id, fencing_token)

                record = connection.execute(
                    """
                    SELECT *
                    FROM agent_tool_executions
                    WHERE task_id = %s AND tool_call_id = %s
                    FOR UPDATE
                    """,
                    (task_id, tool_call_id),
                ).fetchone()
                if record is None:
                    raise ToolCallNotFound
                if (
                    record["status"] != "STARTED"
                    or record["attempt"] != task["attempt"]
                    or record["worker_id"] != worker_id
                    or record["fencing_token"] != fencing_token
                ):
                    raise LeaseLost

                updated = connection.execute(
                    """
                    UPDATE agent_tool_executions
                    SET status = %s,
                        result = %s,
                        error = %s,
                        updated_at = clock_timestamp(),
                        finished_at = clock_timestamp()
                    WHERE id = %s
                      AND status = 'STARTED'
                      AND worker_id = %s
                      AND fencing_token = %s
                      AND EXISTS (
                          SELECT 1
                          FROM agent_tasks AS task
                          WHERE task.id = %s
                            AND task.state = 'RUNNING'
                            AND task.lease_owner = %s
                            AND task.fencing_token = %s
                            AND task.lease_expires_at > clock_timestamp()
                      )
                    RETURNING *
                    """,
                    (
                        outcome,
                        Jsonb(result) if result is not None else None,
                        Jsonb(error) if error is not None else None,
                        record["id"],
                        worker_id,
                        fencing_token,
                        task_id,
                        worker_id,
                        fencing_token,
                    ),
                ).fetchone()
                if updated is None:
                    raise LeaseLost
        return self._serialize(updated)

    # -- observability / audit (tenant-scoped, read-only) ----------------
    def list_executions(
        self, tenant_id: str, task_id, limit: int = 200
    ) -> list[dict[str, Any]] | None:
        with self._connection() as connection:
            task = connection.execute(
                "SELECT id FROM agent_tasks WHERE id=%s AND tenant_id=%s",
                (task_id, tenant_id),
            ).fetchone()
            if task is None:
                return None
            rows = connection.execute(
                """
                SELECT * FROM agent_tool_executions
                WHERE task_id=%s AND tenant_id=%s
                ORDER BY started_at, tool_call_id LIMIT %s
                """,
                (task_id, tenant_id, limit),
            ).fetchall()
        return [self._serialize(row) for row in rows]

    def execution_summary(self, tenant_id: str) -> dict[str, Any]:
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT COUNT(*) AS total,
                    COUNT(*) FILTER (WHERE status='SUCCEEDED') AS succeeded,
                    COUNT(*) FILTER (WHERE status='FAILED') AS failed,
                    COUNT(*) FILTER (WHERE status='UNKNOWN') AS unknown,
                    COUNT(*) FILTER (WHERE status='STARTED') AS started
                FROM agent_tool_executions WHERE tenant_id=%s
                """,
                (tenant_id,),
            ).fetchone()
        return dict(row)


class InMemoryToolExecutionLedger:
    """In-memory ledger with the same semantics as the PostgreSQL ledger.

    Used for offline execution, evaluation and fault-injection tests. Lease
    validation is delegated to the task repository rows so fencing rules are
    identical.
    """

    def __init__(self, repository):
        from datetime import datetime, timezone
        from threading import RLock
        from uuid import uuid4

        self._repository = repository
        self._lock = RLock()
        self._records: dict[tuple[UUID, str], dict[str, Any]] = {}
        self._datetime = datetime
        self._timezone = timezone
        self._uuid4 = uuid4

    def _task_row(self, task_id: UUID, worker_id: str, fencing_token: int):
        repo = self._repository
        key = next((k for k in repo._rows if k[2] == task_id), None)
        row = repo._rows.get(key) if key else None
        repo._validate_memory_lease(row, worker_id, fencing_token)
        return row

    def begin_call(
        self,
        task_id: UUID,
        worker_id: str,
        fencing_token: int,
        *,
        tool_call_id: str,
        tool_name: str,
        idempotency_key: str,
        side_effect_class: SideEffectClass,
        idempotency_supported: bool,
        request_fingerprint: str,
    ) -> dict[str, Any]:
        ToolExecutionLedger._validate_identity(worker_id, fencing_token)
        ToolExecutionLedger._validate_call(
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            idempotency_key=idempotency_key,
            side_effect_class=side_effect_class,
            request_fingerprint=request_fingerprint,
        )
        with self._lock:
            task = self._task_row(task_id, worker_id, fencing_token)
            record = self._records.get((task_id, tool_call_id))
            if record is None:
                if any(
                    item["idempotency_key"] == idempotency_key
                    for (tid, _), item in self._records.items()
                    if tid == task_id
                ):
                    raise ToolCallConflict(
                        "idempotency_key is already assigned to another tool_call_id"
                    )
                now = self._datetime.now(self._timezone.utc).isoformat()
                record = {
                    "id": str(self._uuid4()),
                    "task_id": str(task_id),
                    "tenant_id": task["tenant_id"],
                    "user_id": task["user_id"],
                    "tool_call_id": tool_call_id,
                    "tool_name": tool_name,
                    "idempotency_key": idempotency_key,
                    "side_effect_class": side_effect_class,
                    "idempotency_supported": idempotency_supported,
                    "request_fingerprint": request_fingerprint,
                    "status": "STARTED",
                    "attempt": task["attempt"],
                    "worker_id": worker_id,
                    "fencing_token": fencing_token,
                    "result": None,
                    "error": None,
                    "started_at": now,
                    "updated_at": now,
                    "finished_at": None,
                }
                self._records[(task_id, tool_call_id)] = record
                return {"decision": "EXECUTE", "record": dict(record)}
            expected = {
                "tool_name": tool_name,
                "idempotency_key": idempotency_key,
                "side_effect_class": side_effect_class,
                "idempotency_supported": idempotency_supported,
                "request_fingerprint": request_fingerprint,
            }
            if any(record.get(k) != v for k, v in expected.items()):
                raise ToolCallConflict(
                    "tool_call_id was reused with different call metadata or request payload"
                )
            if record["status"] == "SUCCEEDED":
                return {"decision": "CACHED_RESULT", "record": dict(record)}
            if record["status"] == "STARTED" and record["attempt"] < task["attempt"]:
                record["status"] = "UNKNOWN"
                record["error"] = {
                    "code": "PREVIOUS_ATTEMPT_LOST",
                    "message": "Previous Worker attempt ended without a durable tool outcome",
                }
                record["updated_at"] = self._datetime.now(self._timezone.utc).isoformat()
                record["finished_at"] = record["updated_at"]
            return {"decision": "RECONCILIATION_REQUIRED", "record": dict(record)}

    def complete_call(
        self,
        task_id: UUID,
        worker_id: str,
        fencing_token: int,
        *,
        tool_call_id: str,
        outcome: ToolOutcome,
        result: dict[str, Any] | None = None,
        error: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        ToolExecutionLedger._validate_identity(worker_id, fencing_token)
        if outcome not in _OUTCOMES:
            raise ValueError("outcome must be SUCCEEDED, FAILED, or UNKNOWN")
        _validate_persisted_payload("result", result)
        _validate_persisted_payload("error", error)
        with self._lock:
            task = self._task_row(task_id, worker_id, fencing_token)
            record = self._records.get((task_id, tool_call_id))
            if record is None:
                raise ToolCallNotFound
            if (
                record["status"] != "STARTED"
                or record["attempt"] != task["attempt"]
                or record["worker_id"] != worker_id
                or record["fencing_token"] != fencing_token
            ):
                raise LeaseLost
            now = self._datetime.now(self._timezone.utc).isoformat()
            record["status"] = outcome
            record["result"] = result
            record["error"] = error
            record["updated_at"] = now
            record["finished_at"] = now
            return dict(record)

    def list_unknown_calls(
        self, task_id: UUID, worker_id: str, fencing_token: int
    ) -> list[dict[str, Any]]:
        with self._lock:
            task = self._task_row(task_id, worker_id, fencing_token)
            return [
                dict(record)
                for (tid, _), record in sorted(self._records.items(), key=lambda kv: kv[0][1])
                if tid == task_id
                and (
                    record["status"] == "UNKNOWN"
                    or (record["status"] == "STARTED" and record["attempt"] < task["attempt"])
                )
            ]

    def reconcile_call(
        self,
        task_id: UUID,
        worker_id: str,
        fencing_token: int,
        *,
        tool_call_id: str,
        outcome: Literal["SUCCEEDED", "FAILED"],
        result: dict[str, Any] | None = None,
        error: dict[str, Any] | None = None,
        resolution_source: str = "external_reconciliation",
    ) -> dict[str, Any]:
        if outcome not in {"SUCCEEDED", "FAILED"}:
            raise ValueError("reconciliation outcome must be SUCCEEDED or FAILED")
        _validate_persisted_payload("result", result)
        _validate_persisted_payload("error", error)
        with self._lock:
            task = self._task_row(task_id, worker_id, fencing_token)
            record = self._records.get((task_id, tool_call_id))
            if record is None:
                raise ToolCallNotFound
            reconcilable = record["status"] == "UNKNOWN" or (
                record["status"] == "STARTED" and record["attempt"] < task["attempt"]
            )
            if not reconcilable:
                raise ToolCallConflict("only UNKNOWN or interrupted calls can be reconciled")
            audit = {"reconciled_via": resolution_source[:128]}
            now = self._datetime.now(self._timezone.utc).isoformat()
            record["status"] = outcome
            record["result"] = (
                {**(result or {}), "_reconciliation": audit}
                if outcome == "SUCCEEDED"
                else None
            )
            record["error"] = (
                {**(error or {}), **audit} if outcome == "FAILED" else None
            )
            record["updated_at"] = now
            record["finished_at"] = now
            return dict(record)


    # -- observability / audit (tenant-scoped, read-only) ----------------
    def list_executions(self, tenant_id, task_id, limit: int = 200):
        with self._lock:
            exists = any(
                key[0] == tenant_id and key[2] == task_id
                for key in self._repository._rows
            )
            if not exists:
                return None
            rows = [
                dict(record)
                for (tid, _call), record in self._records.items()
                if tid == task_id and record["tenant_id"] == tenant_id
            ]
            rows.sort(key=lambda r: (r["started_at"], r["tool_call_id"]))
            return rows[:limit]

    def execution_summary(self, tenant_id: str) -> dict[str, Any]:
        with self._lock:
            rows = [
                record for record in self._records.values()
                if record["tenant_id"] == tenant_id
            ]
            return {
                "total": len(rows),
                "succeeded": sum(r["status"] == "SUCCEEDED" for r in rows),
                "failed": sum(r["status"] == "FAILED" for r in rows),
                "unknown": sum(r["status"] == "UNKNOWN" for r in rows),
                "started": sum(r["status"] == "STARTED" for r in rows),
            }
