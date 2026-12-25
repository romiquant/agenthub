from collections.abc import Iterator
from contextlib import contextmanager

import psycopg

from app.config import Settings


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
        # The two-key advisory lock is transaction-scoped. Other upsert requests
        # for the same scope/fact_key wait until this write has completed.
        with psycopg.connect(**self._connection) as connection:
            with connection.transaction():
                connection.execute("SET LOCAL lock_timeout = '15s'")
                connection.execute(
                    "SELECT pg_advisory_xact_lock(hashtext(%s), hashtext(%s))",
                    (scope, fact_key),
                )
                yield
