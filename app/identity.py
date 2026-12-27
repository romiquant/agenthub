"""User identity layer: users, roles, channel identity bindings.

Multi-user, single-company deployment: ``tenant_id`` remains the data
isolation boundary (one default tenant in practice) but there are no
tenants/memberships tables. A user is the identity anchor: Web Chat
login (JWT ``sub``) and Feishu ``open_id`` bindings both resolve to the
same ``users.id``. Passwords/registration belong to an IdP (SSO/OIDC);
AgentHub stores only the user projection, role and status.

Unknown JWT subjects are refused by default. Local development may set
``AUTH_AUTO_PROVISION_USERS=true`` to create a member record on first
sight; production must provision users explicitly (admin API / IdP sync).
"""

import hashlib
import hmac
import secrets
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from threading import RLock
from typing import Any, Protocol

import psycopg
from psycopg.rows import dict_row

from app.auth import Principal
from app.channels.repository import ChannelRepository
from app.config import Settings

ROLES = ("admin", "member", "viewer")
STATUSES = ("active", "disabled")
BINDING_CODE_TTL = timedelta(minutes=10)
BINDING_CODE_PREFIX = "AH-"


class IdentityError(Exception):
    """Identity refused; `reason` is safe to surface."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class UserNotFound(Exception):
    pass


class BindingConflict(Exception):
    """External identity already bound to a different user."""


def _hash_code(code: str) -> str:
    return hashlib.sha256(code.strip().upper().encode()).hexdigest()


def _serialize(row: dict[str, Any]) -> dict[str, Any]:
    result = dict(row)
    for field in ("created_at", "updated_at", "expires_at", "used_at"):
        value = result.get(field)
        if isinstance(value, datetime):
            result[field] = value.isoformat()
    return result


class UserRepository(Protocol):
    def create_user(self, tenant_id: str, user_id: str, display_name: str,
                    role: str) -> dict[str, Any]: ...

    def get_user(self, tenant_id: str, user_id: str) -> dict[str, Any] | None: ...

    def list_users(self, tenant_id: str) -> list[dict[str, Any]]: ...

    def update_user(self, tenant_id: str, user_id: str,
                    fields: dict[str, Any]) -> dict[str, Any] | None: ...

    def create_binding_code(self, tenant_id: str, user_id: str, channel: str,
                            code_hash: str,
                            expires_at: datetime) -> dict[str, Any]: ...

    def consume_binding_code(self, code_hash: str,
                             channel: str) -> dict[str, Any] | None:
        """Atomically mark a code used; None if unknown/used/expired."""
        ...


class PostgresUserRepository:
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

    def create_user(self, tenant_id, user_id, display_name, role):
        with self._connection() as connection:
            row = connection.execute(
                """
                INSERT INTO users (id, tenant_id, display_name, role)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (tenant_id, id) DO NOTHING
                RETURNING *
                """,
                (user_id, tenant_id, display_name, role),
            ).fetchone()
            if row is None:
                row = connection.execute(
                    "SELECT * FROM users WHERE tenant_id=%s AND id=%s",
                    (tenant_id, user_id),
                ).fetchone()
                connection.commit()
                return {**_serialize(row), "created": False}
            connection.commit()
        return {**_serialize(row), "created": True}

    def get_user(self, tenant_id, user_id):
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM users WHERE tenant_id=%s AND id=%s",
                (tenant_id, user_id),
            ).fetchone()
        return _serialize(row) if row else None

    def list_users(self, tenant_id):
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM users WHERE tenant_id=%s ORDER BY created_at, id",
                (tenant_id,),
            ).fetchall()
        return [_serialize(row) for row in rows]

    def update_user(self, tenant_id, user_id, fields):
        allowed = {k: v for k, v in fields.items()
                   if k in ("display_name", "role", "status")}
        if not allowed:
            return self.get_user(tenant_id, user_id)
        assignments = ", ".join(f"{key}=%s" for key in allowed)
        with self._connection() as connection:
            row = connection.execute(
                f"UPDATE users SET {assignments}, updated_at=NOW() "
                "WHERE tenant_id=%s AND id=%s RETURNING *",
                (*allowed.values(), tenant_id, user_id),
            ).fetchone()
            connection.commit()
        return _serialize(row) if row else None

    def create_binding_code(self, tenant_id, user_id, channel, code_hash,
                            expires_at):
        with self._connection() as connection:
            row = connection.execute(
                """
                INSERT INTO binding_codes
                    (code_hash, tenant_id, user_id, channel, expires_at)
                VALUES (%s, %s, %s, %s, %s)
                RETURNING *
                """,
                (code_hash, tenant_id, user_id, channel, expires_at),
            ).fetchone()
            connection.commit()
        return _serialize(row)

    def consume_binding_code(self, code_hash, channel):
        with self._connection() as connection:
            row = connection.execute(
                """
                UPDATE binding_codes SET used_at=NOW()
                WHERE code_hash=%s AND channel=%s AND used_at IS NULL
                  AND expires_at > NOW()
                RETURNING *
                """,
                (code_hash, channel),
            ).fetchone()
            connection.commit()
        return _serialize(row) if row else None


class InMemoryUserRepository:
    def __init__(self):
        self._lock = RLock()
        self.users: dict[tuple[str, str], dict[str, Any]] = {}
        self.codes: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    def create_user(self, tenant_id, user_id, display_name, role):
        with self._lock:
            existing = self.users.get((tenant_id, user_id))
            if existing is not None:
                return {**existing, "created": False}
            row = {
                "id": user_id, "tenant_id": tenant_id,
                "display_name": display_name, "role": role,
                "status": "active",
                "created_at": self._now(), "updated_at": self._now(),
            }
            self.users[(tenant_id, user_id)] = row
            return {**row, "created": True}

    def get_user(self, tenant_id, user_id):
        with self._lock:
            row = self.users.get((tenant_id, user_id))
            return dict(row) if row else None

    def list_users(self, tenant_id):
        with self._lock:
            return [dict(r) for (t, _), r in self.users.items() if t == tenant_id]

    def update_user(self, tenant_id, user_id, fields):
        with self._lock:
            row = self.users.get((tenant_id, user_id))
            if row is None:
                return None
            for key in ("display_name", "role", "status"):
                if key in fields:
                    row[key] = fields[key]
            row["updated_at"] = self._now()
            return dict(row)

    def create_binding_code(self, tenant_id, user_id, channel, code_hash,
                            expires_at):
        with self._lock:
            row = {
                "code_hash": code_hash, "tenant_id": tenant_id,
                "user_id": user_id, "channel": channel,
                "expires_at": expires_at.isoformat()
                if isinstance(expires_at, datetime) else expires_at,
                "used_at": None, "created_at": self._now(),
            }
            self.codes[code_hash] = row
            return dict(row)

    def consume_binding_code(self, code_hash, channel):
        with self._lock:
            row = self.codes.get(code_hash)
            if row is None or row["channel"] != channel or row["used_at"]:
                return None
            expires_at = row["expires_at"]
            if isinstance(expires_at, str):
                expires_at = datetime.fromisoformat(expires_at)
            if datetime.now(timezone.utc) >= expires_at:
                return None
            row["used_at"] = self._now()
            return dict(row)


class IdentityService:
    def __init__(
        self,
        users: UserRepository,
        channels: ChannelRepository,
        *,
        auto_provision: bool = False,
        binding_code_ttl: timedelta = BINDING_CODE_TTL,
    ):
        self._users = users
        self._channels = channels
        self._auto_provision = auto_provision
        self._binding_code_ttl = binding_code_ttl

    # -- user administration ----------------------------------------------
    def create_user(self, tenant_id: str, user_id: str,
                    display_name: str = "", role: str = "member") -> dict[str, Any]:
        if role not in ROLES:
            raise IdentityError("invalid_role")
        if not user_id.strip():
            raise IdentityError("invalid_user_id")
        return self._users.create_user(tenant_id, user_id, display_name, role)

    def get_user(self, tenant_id: str, user_id: str) -> dict[str, Any] | None:
        return self._users.get_user(tenant_id, user_id)

    def list_users(self, tenant_id: str) -> list[dict[str, Any]]:
        return self._users.list_users(tenant_id)

    def update_user(self, tenant_id: str, user_id: str,
                    fields: dict[str, Any]) -> dict[str, Any]:
        if "role" in fields and fields["role"] not in ROLES:
            raise IdentityError("invalid_role")
        if "status" in fields and fields["status"] not in STATUSES:
            raise IdentityError("invalid_status")
        updated = self._users.update_user(tenant_id, user_id, fields)
        if updated is None:
            raise UserNotFound
        return updated

    def has_any_user(self, tenant_id: str) -> bool:
        return bool(self._users.list_users(tenant_id))

    # -- principal resolution ----------------------------------------------
    def resolve_principal(self, principal: Principal) -> Principal:
        """Attach the stored role; refuse unknown/disabled users.

        The JWT role claim is never trusted over the stored record.
        """
        user = self._users.get_user(principal.tenant_id, principal.user_id)
        if user is None:
            if not self._auto_provision:
                raise IdentityError("unknown_user")
            user = self.create_user(
                principal.tenant_id, principal.user_id,
                role=principal.role if principal.role in ROLES else "member",
            )
        if user["status"] != "active":
            raise IdentityError("user_disabled")
        return replace(principal, role=user["role"])

    def resolve_channel_identity(
        self, channel: str, external_id: str
    ) -> Principal | None:
        """External id (Feishu open_id) -> active user principal, or None."""
        bound = self._channels.resolve_identity(channel, external_id)
        if bound is None:
            return None
        try:
            return self.resolve_principal(
                Principal(tenant_id=bound.tenant_id, user_id=bound.user_id)
            )
        except IdentityError:
            return None

    # -- bindings ------------------------------------------------------------
    def issue_binding_code(self, principal: Principal,
                           channel: str = "feishu") -> dict[str, Any]:
        if principal.role == "viewer":
            raise IdentityError("viewer_read_only")
        code = BINDING_CODE_PREFIX + secrets.token_hex(4).upper()
        expires_at = datetime.now(timezone.utc) + self._binding_code_ttl
        self._users.create_binding_code(
            principal.tenant_id, principal.user_id, channel,
            _hash_code(code), expires_at,
        )
        return {
            "code": code, "channel": channel,
            "expires_at": expires_at.isoformat(),
        }

    def bind_with_code(self, channel: str, external_id: str,
                       code: str) -> Principal:
        """Consume a one-time code and bind external_id to its user.

        Conflict (external id already bound to someone else) refuses and
        does not consume... note the code is consumed atomically first;
        on conflict the code is burned, fail-closed.
        """
        existing = self._channels.resolve_identity(channel, external_id)
        record = self._users.consume_binding_code(_hash_code(code), channel)
        if record is None:
            raise IdentityError("invalid_binding_code")
        principal = Principal(
            tenant_id=record["tenant_id"], user_id=record["user_id"]
        )
        if existing is not None and (
            existing.tenant_id != principal.tenant_id
            or existing.user_id != principal.user_id
        ):
            raise BindingConflict("external identity bound to another user")
        user = self._users.get_user(principal.tenant_id, principal.user_id)
        if user is None or user["status"] != "active":
            raise IdentityError("user_disabled")
        self._channels.bind_identity(channel, external_id, principal)
        return replace(principal, role=user["role"])

    def admin_bind(self, tenant_id: str, user_id: str, channel: str,
                   external_id: str) -> dict[str, Any]:
        user = self._users.get_user(tenant_id, user_id)
        if user is None:
            raise UserNotFound
        existing = self._channels.resolve_identity(channel, external_id)
        if existing is not None and (
            existing.tenant_id != tenant_id or existing.user_id != user_id
        ):
            raise BindingConflict("external identity bound to another user")
        return self._channels.bind_identity(
            channel, external_id,
            Principal(tenant_id=tenant_id, user_id=user_id),
        )

    def list_bindings(self, principal: Principal) -> list[dict[str, Any]]:
        return self._channels.list_identities(principal)

    def unbind(self, principal: Principal, channel: str,
               external_id: str) -> bool:
        return self._channels.unbind_identity(channel, external_id, principal)

    @staticmethod
    def code_matches(text: str) -> str | None:
        """Extract a binding code from a chat message, if present."""
        for token in text.replace("绑定", " ").split():
            candidate = token.strip().upper()
            if candidate.startswith(BINDING_CODE_PREFIX) and len(candidate) >= 8:
                return candidate
        return None


def verify_code_hash(code: str, code_hash: str) -> bool:
    return hmac.compare_digest(_hash_code(code), code_hash)
