from collections.abc import Iterator
from contextlib import contextmanager

import psycopg

from app.config import Settings


class FactLockUnavailable(Exception):
    """Raised when the database-backed fact lock cannot be acquired."""


class PostgresFactLock:
    """Serialize writes for the same tenant/user + stable fact key."""

    def __init__(self, settings: Settings):
        self._connection = {
            "host": settings.postgres_host,
            "port": settings.postgres_port,
            "dbname": settings.postgres_db,
            "user": settings.postgres_user,
            "password": settings.postgres_password,
            "connect_timeout": 5,
        }

    @contextmanager
    def hold(self, scope: str, fact_key: str) -> Iterator[None]:
        # Keep this connection/transaction open while the Mem0 operation uses its
        # own PostgreSQL connection. The xact lock is global across API workers.
        try:
            connection = psycopg.connect(**self._connection)
        except psycopg.Error as exc:
            raise FactLockUnavailable("Could not connect to PostgreSQL fact-lock store") from exc

        try:
            with connection.transaction():
                try:
                    connection.execute("SET LOCAL lock_timeout = '15s'")
                    connection.execute(
                        "SELECT pg_advisory_xact_lock(hashtext(%s), hashtext(%s))",
                        (scope, fact_key),
                    )
                except psycopg.Error as exc:
                    raise FactLockUnavailable("Could not acquire PostgreSQL fact lock") from exc
                yield
        finally:
            connection.close()
