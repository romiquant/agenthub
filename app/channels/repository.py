"""Channel-layer persistence: conversations, messages, identities, approvals.

Postgres and in-memory implementations share one protocol, mirroring the
task repository pattern. Tenant/user scoping is enforced in every query:
a row owned by someone else is indistinguishable from a missing row.
"""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from threading import RLock
from typing import Any, Protocol
from uuid import UUID, uuid4

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from app.auth import Principal
from app.config import Settings


class ConversationNotFound(Exception):
    """Conversation absent or not owned by the caller."""


class ApprovalNotFound(Exception):
    """Approval absent or not owned by the caller."""


class ChannelRepository(Protocol):
    def create_conversation(
        self, principal: Principal, channel: str, title: str,
        channel_conversation_key: str | None = None,
    ) -> dict[str, Any]: ...

    def get_conversation(
        self, principal: Principal, conversation_id: UUID
    ) -> dict[str, Any] | None: ...

    def list_conversations(
        self, principal: Principal, limit: int = 50
    ) -> list[dict[str, Any]]: ...

    def add_message(
        self, principal: Principal, conversation_id: UUID, role: str,
        content: str, channel_message_id: str | None = None,
        task_id: UUID | None = None,
    ) -> tuple[dict[str, Any], bool]:
        """Insert a message; returns (row, created). Dedup on
        (conversation_id, channel_message_id): a redelivery returns the
        existing row with created=False."""
        ...

    def list_messages(
        self, principal: Principal, conversation_id: UUID,
        limit: int = 50, offset: int = 0,
    ) -> list[dict[str, Any]]: ...

    def bind_identity(
        self, channel: str, external_id: str, principal: Principal
    ) -> dict[str, Any]: ...

    def resolve_identity(
        self, channel: str, external_id: str
    ) -> Principal | None: ...

    def list_identities(self, principal: Principal) -> list[dict[str, Any]]: ...

    def unbind_identity(
        self, channel: str, external_id: str, principal: Principal
    ) -> bool: ...

    def create_approval(
        self, principal: Principal, conversation_id: UUID | None,
        token_hash: str, proposal: dict[str, Any], expires_at: datetime,
        initiator_external_id: str | None = None,
    ) -> dict[str, Any]: ...

    def get_approval(
        self, principal: Principal, approval_id: UUID
    ) -> dict[str, Any] | None: ...

    def list_pending_approvals(
        self, principal: Principal, conversation_id: UUID
    ) -> list[dict[str, Any]]: ...

    def transition_approval(
        self, principal: Principal, approval_id: UUID,
        from_status: str, to_status: str,
    ) -> dict[str, Any] | None:
        """Atomic compare-and-set on approval status; None if the row is
        not in from_status (already decided/consumed) or not owned."""
        ...


def _serialize(row: dict[str, Any]) -> dict[str, Any]:
    result = dict(row)
    for field in ("id", "conversation_id", "task_id"):
        if result.get(field) is not None:
            result[field] = str(result[field])
    for field in ("created_at", "updated_at", "expires_at", "decided_at"):
        value = result.get(field)
        if isinstance(value, datetime):
            result[field] = value.isoformat()
    return result


class PostgresChannelRepository:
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

    def create_conversation(self, principal, channel, title,
                            channel_conversation_key=None):
        with self._connection() as connection:
            row = connection.execute(
                """
                INSERT INTO conversations
                    (tenant_id, user_id, channel, channel_conversation_key, title)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (channel, channel_conversation_key)
                    WHERE channel_conversation_key IS NOT NULL
                DO UPDATE SET updated_at = NOW()
                RETURNING *
                """,
                (principal.tenant_id, principal.user_id, channel,
                 channel_conversation_key, title),
            ).fetchone()
            connection.commit()
        return _serialize(row)

    def get_conversation(self, principal, conversation_id):
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM conversations WHERE id=%s AND tenant_id=%s AND user_id=%s",
                (conversation_id, principal.tenant_id, principal.user_id),
            ).fetchone()
        return _serialize(row) if row else None

    def list_conversations(self, principal, limit=50):
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT * FROM conversations
                WHERE tenant_id=%s AND user_id=%s
                ORDER BY created_at DESC LIMIT %s
                """,
                (principal.tenant_id, principal.user_id, limit),
            ).fetchall()
        return [_serialize(row) for row in rows]

    def add_message(self, principal, conversation_id, role, content,
                    channel_message_id=None, task_id=None):
        with self._connection() as connection:
            row = connection.execute(
                """
                INSERT INTO messages
                    (conversation_id, tenant_id, user_id, role, content,
                     channel_message_id, task_id)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (conversation_id, channel_message_id)
                    WHERE channel_message_id IS NOT NULL
                DO NOTHING
                RETURNING *
                """,
                (conversation_id, principal.tenant_id, principal.user_id,
                 role, content, channel_message_id, task_id),
            ).fetchone()
            if row is None:
                row = connection.execute(
                    """
                    SELECT * FROM messages
                    WHERE conversation_id=%s AND channel_message_id=%s
                    """,
                    (conversation_id, channel_message_id),
                ).fetchone()
                connection.commit()
                return _serialize(row), False
            connection.execute(
                "UPDATE conversations SET updated_at=NOW() WHERE id=%s",
                (conversation_id,),
            )
            connection.commit()
        return _serialize(row), True

    def list_messages(self, principal, conversation_id, limit=50, offset=0):
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT * FROM messages
                WHERE conversation_id=%s AND tenant_id=%s AND user_id=%s
                ORDER BY created_at, id LIMIT %s OFFSET %s
                """,
                (conversation_id, principal.tenant_id, principal.user_id,
                 limit, offset),
            ).fetchall()
        return [_serialize(row) for row in rows]

    def bind_identity(self, channel, external_id, principal):
        with self._connection() as connection:
            row = connection.execute(
                """
                INSERT INTO channel_identities
                    (channel, external_id, tenant_id, user_id)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (channel, external_id) DO NOTHING
                RETURNING *
                """,
                (channel, external_id, principal.tenant_id, principal.user_id),
            ).fetchone()
            if row is None:
                # Already bound (to this user or another); caller checks
                # ownership via resolve_identity. Never overwrite.
                row = connection.execute(
                    "SELECT * FROM channel_identities "
                    "WHERE channel=%s AND external_id=%s",
                    (channel, external_id),
                ).fetchone()
            connection.commit()
        return _serialize(row)

    def list_identities(self, principal):
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT * FROM channel_identities
                WHERE tenant_id=%s AND user_id=%s ORDER BY channel, external_id
                """,
                (principal.tenant_id, principal.user_id),
            ).fetchall()
        return [_serialize(row) for row in rows]

    def unbind_identity(self, channel, external_id, principal):
        with self._connection() as connection:
            row = connection.execute(
                """
                DELETE FROM channel_identities
                WHERE channel=%s AND external_id=%s
                  AND tenant_id=%s AND user_id=%s
                RETURNING external_id
                """,
                (channel, external_id, principal.tenant_id, principal.user_id),
            ).fetchone()
            connection.commit()
        return row is not None

    def resolve_identity(self, channel, external_id):
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT tenant_id, user_id FROM channel_identities
                WHERE channel=%s AND external_id=%s
                """,
                (channel, external_id),
            ).fetchone()
        if row is None:
            return None
        return Principal(tenant_id=row["tenant_id"], user_id=row["user_id"])

    def create_approval(self, principal, conversation_id, token_hash,
                        proposal, expires_at, initiator_external_id=None):
        with self._connection() as connection:
            row = connection.execute(
                """
                INSERT INTO approvals
                    (conversation_id, tenant_id, user_id,
                     initiator_external_id, token_hash, proposal, expires_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                RETURNING *
                """,
                (conversation_id, principal.tenant_id, principal.user_id,
                 initiator_external_id, token_hash, Jsonb(proposal), expires_at),
            ).fetchone()
            connection.commit()
        return _serialize(row)

    def get_approval(self, principal, approval_id):
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM approvals WHERE id=%s AND tenant_id=%s AND user_id=%s",
                (approval_id, principal.tenant_id, principal.user_id),
            ).fetchone()
        return _serialize(row) if row else None

    def list_pending_approvals(self, principal, conversation_id):
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT * FROM approvals
                WHERE conversation_id=%s AND tenant_id=%s AND user_id=%s
                  AND status='pending'
                ORDER BY created_at
                """,
                (conversation_id, principal.tenant_id, principal.user_id),
            ).fetchall()
        return [_serialize(row) for row in rows]

    def transition_approval(self, principal, approval_id, from_status, to_status):
        with self._connection() as connection:
            row = connection.execute(
                """
                UPDATE approvals SET status=%s, decided_at=NOW()
                WHERE id=%s AND tenant_id=%s AND user_id=%s AND status=%s
                RETURNING *
                """,
                (to_status, approval_id, principal.tenant_id,
                 principal.user_id, from_status),
            ).fetchone()
            connection.commit()
        return _serialize(row) if row else None


    def approval_summary(self, tenant_id: str) -> dict[str, Any]:
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT COUNT(*) AS total,
                    COUNT(*) FILTER (WHERE status='approved') AS approved,
                    COUNT(*) FILTER (WHERE status='rejected') AS rejected,
                    COUNT(*) FILTER (WHERE status='consumed') AS consumed,
                    COUNT(*) FILTER (
                        WHERE status='expired'
                           OR (status='pending' AND expires_at <= NOW())
                    ) AS expired,
                    COUNT(*) FILTER (
                        WHERE status='pending' AND expires_at > NOW()
                    ) AS pending
                FROM approvals WHERE tenant_id=%s
                """,
                (tenant_id,),
            ).fetchone()
        return dict(row)


class InMemoryChannelRepository:
    """Thread-safe in-memory channel repository for unit and API tests."""

    def __init__(self):
        self._lock = RLock()
        self.conversations: dict[UUID, dict[str, Any]] = {}
        self.messages: list[dict[str, Any]] = []
        self.identities: dict[tuple[str, str], Principal] = {}
        self.approvals: dict[UUID, dict[str, Any]] = {}

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    def create_conversation(self, principal, channel, title,
                            channel_conversation_key=None):
        with self._lock:
            if channel_conversation_key is not None:
                for row in self.conversations.values():
                    if (row["channel"] == channel
                            and row["channel_conversation_key"]
                            == channel_conversation_key):
                        return dict(row)
            row = {
                "id": str(uuid4()),
                "tenant_id": principal.tenant_id,
                "user_id": principal.user_id,
                "channel": channel,
                "channel_conversation_key": channel_conversation_key,
                "title": title,
                "created_at": self._now(),
                "updated_at": self._now(),
            }
            self.conversations[UUID(row["id"])] = row
            return dict(row)

    def get_conversation(self, principal, conversation_id):
        with self._lock:
            row = self.conversations.get(conversation_id)
            if row is None or row["tenant_id"] != principal.tenant_id \
                    or row["user_id"] != principal.user_id:
                return None
            return dict(row)

    def list_conversations(self, principal, limit=50):
        with self._lock:
            rows = [
                dict(row) for row in self.conversations.values()
                if row["tenant_id"] == principal.tenant_id
                and row["user_id"] == principal.user_id
            ]
            rows.sort(key=lambda r: r["created_at"], reverse=True)
            return rows[:limit]

    def add_message(self, principal, conversation_id, role, content,
                    channel_message_id=None, task_id=None):
        with self._lock:
            if channel_message_id is not None:
                for row in self.messages:
                    if (row["conversation_id"] == str(conversation_id)
                            and row["channel_message_id"] == channel_message_id):
                        return dict(row), False
            row = {
                "id": str(uuid4()),
                "conversation_id": str(conversation_id),
                "tenant_id": principal.tenant_id,
                "user_id": principal.user_id,
                "role": role,
                "content": content,
                "channel_message_id": channel_message_id,
                "task_id": str(task_id) if task_id else None,
                "created_at": self._now(),
            }
            self.messages.append(row)
            return dict(row), True

    def list_messages(self, principal, conversation_id, limit=50, offset=0):
        with self._lock:
            rows = [
                dict(row) for row in self.messages
                if row["conversation_id"] == str(conversation_id)
                and row["tenant_id"] == principal.tenant_id
                and row["user_id"] == principal.user_id
            ]
            return rows[offset:offset + limit]

    def bind_identity(self, channel, external_id, principal):
        with self._lock:
            existing = self.identities.get((channel, external_id))
            if existing is None:
                self.identities[(channel, external_id)] = principal
                existing = principal
            return {
                "channel": channel, "external_id": external_id,
                "tenant_id": existing.tenant_id, "user_id": existing.user_id,
            }

    def list_identities(self, principal):
        with self._lock:
            return [
                {"channel": channel, "external_id": external_id,
                 "tenant_id": owner.tenant_id, "user_id": owner.user_id}
                for (channel, external_id), owner in self.identities.items()
                if owner.tenant_id == principal.tenant_id
                and owner.user_id == principal.user_id
            ]

    def unbind_identity(self, channel, external_id, principal):
        with self._lock:
            owner = self.identities.get((channel, external_id))
            if owner is None or owner.tenant_id != principal.tenant_id \
                    or owner.user_id != principal.user_id:
                return False
            del self.identities[(channel, external_id)]
            return True

    def resolve_identity(self, channel, external_id):
        with self._lock:
            return self.identities.get((channel, external_id))

    def create_approval(self, principal, conversation_id, token_hash,
                        proposal, expires_at, initiator_external_id=None):
        with self._lock:
            row = {
                "id": str(uuid4()),
                "conversation_id": str(conversation_id) if conversation_id else None,
                "tenant_id": principal.tenant_id,
                "user_id": principal.user_id,
                "initiator_external_id": initiator_external_id,
                "token_hash": token_hash,
                "status": "pending",
                "proposal": json.loads(json.dumps(proposal)),
                "expires_at": expires_at.isoformat()
                if isinstance(expires_at, datetime) else expires_at,
                "decided_at": None,
                "created_at": self._now(),
            }
            self.approvals[UUID(row["id"])] = row
            return dict(row)

    def get_approval(self, principal, approval_id):
        with self._lock:
            row = self.approvals.get(approval_id)
            if row is None or row["tenant_id"] != principal.tenant_id \
                    or row["user_id"] != principal.user_id:
                return None
            return dict(row)

    def list_pending_approvals(self, principal, conversation_id):
        with self._lock:
            return [
                dict(row) for row in self.approvals.values()
                if row["conversation_id"] == str(conversation_id)
                and row["tenant_id"] == principal.tenant_id
                and row["user_id"] == principal.user_id
                and row["status"] == "pending"
            ]

    def transition_approval(self, principal, approval_id, from_status, to_status):
        with self._lock:
            row = self.approvals.get(approval_id)
            if row is None or row["tenant_id"] != principal.tenant_id \
                    or row["user_id"] != principal.user_id \
                    or row["status"] != from_status:
                return None
            row["status"] = to_status
            row["decided_at"] = self._now()
            return dict(row)

    def approval_summary(self, tenant_id: str) -> dict[str, Any]:
        with self._lock:
            rows = [
                row for row in self.approvals.values()
                if row["tenant_id"] == tenant_id
            ]
            now = datetime.now(timezone.utc)

            def is_expired(row: dict[str, Any]) -> bool:
                if row["status"] == "expired":
                    return True
                if row["status"] != "pending":
                    return False
                expires = row["expires_at"]
                if isinstance(expires, str):
                    expires = datetime.fromisoformat(expires)
                return now >= expires

            return {
                "total": len(rows),
                "approved": sum(r["status"] == "approved" for r in rows),
                "rejected": sum(r["status"] == "rejected" for r in rows),
                "consumed": sum(r["status"] == "consumed" for r in rows),
                "expired": sum(is_expired(r) for r in rows),
                "pending": sum(
                    r["status"] == "pending" and not is_expired(r) for r in rows
                ),
            }
