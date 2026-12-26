import os
import uuid
from contextlib import suppress
from concurrent.futures import ThreadPoolExecutor

import pytest

from app.auth import Principal
from app.config import get_settings
from app.memory.factory import create_memory_provider
from app.memory.lock import PostgresFactLock
from app.memory.service import MemoryNotFound, MemoryService


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("RUN_MEM0_INTEGRATION") != "1",
        reason="set RUN_MEM0_INTEGRATION=1 to run against PostgreSQL + Mem0 and a real LLM API",
    ),
]


def test_mem0_pgvector_add_search_get_update_delete():
    settings = get_settings()
    service = MemoryService(create_memory_provider(settings), fact_lock=PostgresFactLock(settings))
    principal = Principal(tenant_id="integration", user_id=f"pytest-{uuid.uuid4().hex}")
    source = {
        "type": "task",
        "id": f"integration-{uuid.uuid4().hex}",
        "message_id": "pytest-message",
        "skill_id": "integration-test",
    }
    created_ids = []

    try:
        created = service.add(
            principal,
            [{"role": "user", "content": "For this integration test, my preferred editor is Vim."}],
            source=source,
            write_intent="explicit_user_request",
        )
        created_ids.extend(item["id"] for item in created.get("results", []) if item.get("id"))
        assert created_ids, f"Mem0 did not return an added memory: {created!r}"

        memory_id = created_ids[0]
        fetched = service.get(principal, memory_id)
        assert fetched["user_id"] == service._scope(principal)
        assert fetched["metadata"]["agenthub_source"] == source

        other_tenant = Principal(tenant_id="another-tenant", user_id=principal.user_id)
        with pytest.raises(MemoryNotFound):
            service.get(other_tenant, memory_id)

        search = service.search(principal, "Which editor do I prefer?", 5)
        assert any(item.get("id") == memory_id for item in search.get("results", []))

        updated = service.update(principal, memory_id, "The preferred editor is now Neovim.")
        assert updated["memory"] == "The preferred editor is now Neovim."
        assert updated["metadata"]["agenthub_source"] == source

        service.delete(principal, memory_id)
        created_ids.clear()
        with pytest.raises(MemoryNotFound):
            service.get(principal, memory_id)
        assert not any(
            item.get("id") == memory_id
            for item in service.search(principal, "Which editor do I prefer?", 5).get("results", [])
        )
        assert not any(
            item.get("id") == memory_id
            for item in service.get_all(principal, 20).get("results", [])
        )
    finally:
        try:
            for memory_id in created_ids:
                with suppress(MemoryNotFound):
                    service.delete(principal, memory_id)
        finally:
            service.close()



def test_concurrent_fact_upserts_create_only_one_memory():
    settings = get_settings()
    service = MemoryService(create_memory_provider(settings), fact_lock=PostgresFactLock(settings))
    principal = Principal(tenant_id="integration", user_id=f"concurrent-{uuid.uuid4().hex}")
    fact_key = "profile.backend_language"
    source_a = {"type": "conversation", "id": f"conversation-{uuid.uuid4().hex}"}
    source_b = {"type": "task", "id": f"task-{uuid.uuid4().hex}"}

    def write(text, source):
        return service.upsert_fact(principal, fact_key, text, source, write_intent="explicit_user_request")

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(
                pool.map(
                    lambda args: write(*args),
                    [("Uses Go", source_a), ("Uses Python", source_b)],
                )
            )

        memory_ids = {result["memory"]["id"] for result in results}
        assert len(memory_ids) == 1

        rows = service.get_all(principal, 100)["results"]
        matching = [
            row
            for row in rows
            if row.get("metadata", {}).get("agenthub_fact_key") == fact_key
        ]
        assert len(matching) == 1
        actual_sources = {
            (source["type"], source["id"])
            for source in matching[0]["metadata"]["agenthub_sources"]
        }
        assert actual_sources == {
            (source_a["type"], source_a["id"]),
            (source_b["type"], source_b["id"]),
        }
    finally:
        service.close()
