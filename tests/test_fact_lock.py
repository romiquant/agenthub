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



def test_concurrent_memory_fact_upserts_keep_one_record_and_both_sources():
    from app.auth import Principal
    from app.memory.service import MemoryService

    class FakeProvider:
        def __init__(self):
            self.rows = {}
            self.next_id = 1

        def add(self, messages, *, scope, metadata=None, infer=True):
            memory_id = f"fake-{self.next_id}"
            self.next_id += 1
            record = {
                "id": memory_id,
                "user_id": scope,
                "memory": messages[0]["content"],
                "metadata": metadata or {},
            }
            self.rows[memory_id] = record
            return {"results": [{"id": memory_id, "event": "ADD"}]}

        def get_all(self, *, scope, top_k, filters=None):
            records = [
                row
                for row in self.rows.values()
                if row["user_id"] == scope
                and all(row["metadata"].get(key) == value for key, value in (filters or {}).items())
            ]
            return {"results": records[:top_k]}

        def get(self, memory_id):
            return self.rows.get(memory_id)

        def update(self, memory_id, *, text, metadata=None):
            self.rows[memory_id]["memory"] = text
            if metadata:
                self.rows[memory_id]["metadata"].update(metadata)
            return {"message": "updated"}

        def search(self, query, *, scope, top_k):
            return {"results": []}

        def delete(self, memory_id):
            del self.rows[memory_id]
            return {"message": "deleted"}

        def close(self):
            return None

    settings = get_settings()
    provider = FakeProvider()
    service = MemoryService(provider, fact_lock=PostgresFactLock(settings))
    principal = Principal(tenant_id="lock-test", user_id=f"user-{uuid.uuid4().hex}")
    source_a = {"type": "conversation", "id": "conversation-a"}
    source_b = {"type": "task", "id": "task-b"}

    def upsert(args):
        value, source = args
        return service.upsert_fact(principal, "profile.backend_language", value, source, write_intent="explicit_user_request")

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(upsert, [("Uses Go", source_a), ("Uses Python", source_b)]))

        assert len({item["memory"]["id"] for item in results}) == 1
        rows = service.get_all(principal, 20)["results"]
        assert len(rows) == 1
        assert rows[0]["metadata"]["agenthub_fact_key"] == "profile.backend_language"
        actual_sources = {
            (item["type"], item["id"])
            for item in rows[0]["metadata"]["agenthub_sources"]
        }
        assert actual_sources == {
            (source_a["type"], source_a["id"]),
            (source_b["type"], source_b["id"]),
        }
        assert rows[0]["memory"] in {"Uses Go", "Uses Python"}
    finally:
        service.close()
