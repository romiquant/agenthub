import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest

from app.config import get_settings
from app.memory.lock import PostgresFactLock


pytestmark = [
    pytest.mark.postgres,
    pytest.mark.skipif(
        os.getenv("RUN_POSTGRES_LOCK_TESTS") != "1",
        reason="set RUN_POSTGRES_LOCK_TESTS=1 to verify advisory locking against PostgreSQL",
    ),
]


def test_same_scope_and_fact_key_are_serialized_across_connections():
    lock = PostgresFactLock(get_settings())
    scope = f"lock-test-{uuid.uuid4().hex}"
    fact_key = "profile.backend_language"
    state_lock = threading.Lock()
    active = 0
    max_active = 0

    def critical_section():
        nonlocal active, max_active
        with lock.hold(scope, fact_key):
            with state_lock:
                active += 1
                max_active = max(max_active, active)
            time.sleep(0.15)
            with state_lock:
                active -= 1

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda _: critical_section(), range(4)))

    assert max_active == 1
    assert active == 0
