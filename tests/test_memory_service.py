from contextlib import contextmanager

import pytest

from app.auth import Principal
from app.memory.service import MemoryConflict, MemoryNotFound, MemoryService


class FakeFactLock:
    def __init__(self):
        self.acquired = []

    @contextmanager
    def hold(self, scope, fact_key):
        self.acquired.append((scope, fact_key))
        yield


class FakeProvider:
    def __init__(self):
        self.rows = {}
        self.calls = []
        self.next_id = 1

    def add(self, messages, *, scope, metadata=None, infer=True):
        self.calls.append(("add", scope, metadata, infer))
        memory_id = f"memory-{self.next_id}"
        self.next_id += 1
        self.rows[memory_id] = {
            "id": memory_id,
            "user_id": scope,
            "memory": messages[-1]["content"],
            "metadata": metadata or {},
        }
        return {"results": [{"id": memory_id, "event": "ADD"}]}

    def search(self, query, *, scope, top_k):
        self.calls.append(("search", scope, top_k))
        rows = [row for row in self.rows.values() if row["user_id"] == scope]
        return {"results": rows[:top_k]}

    def get_all(self, *, scope, top_k, filters=None):
        self.calls.append(("get_all", scope, top_k, filters))
        rows = [
            row
            for row in self.rows.values()
            if row["user_id"] == scope
            and all(row.get("metadata", {}).get(key) == value for key, value in (filters or {}).items())
        ]
        return {"results": rows[:top_k]}

    def get(self, memory_id):
        self.calls.append(("get", memory_id))
        return self.rows.get(memory_id)

    def update(self, memory_id, *, text, metadata=None):
        self.calls.append(("update", memory_id, text, metadata))
        self.rows[memory_id]["memory"] = text
        if metadata:
            self.rows[memory_id]["metadata"].update(metadata)
        return {"message": "updated"}

    def delete(self, memory_id):
        self.calls.append(("delete", memory_id))
        del self.rows[memory_id]
        return {"deleted": True, "id": memory_id}


def principal(tenant_id="tenant-a", user_id="user-1"):
    return Principal(tenant_id=tenant_id, user_id=user_id)


def test_scope_is_stable_and_tenant_aware():
    first = MemoryService._scope(principal("tenant-a", "user-1"))
    same = MemoryService._scope(principal("tenant-a", "user-1"))
    other_tenant = MemoryService._scope(principal("tenant-b", "user-1"))
    other_user = MemoryService._scope(principal("tenant-a", "user-2"))

    assert first == same
    assert first.startswith("ah_")
    assert first != other_tenant
    assert first != other_user


def test_scope_encoding_avoids_delimiter_collisions():
    left = MemoryService._scope(principal("a:b", "c"))
    right = MemoryService._scope(principal("a", "b:c"))
    assert left != right


def test_add_search_and_list_always_use_derived_scope():
    provider = FakeProvider()
    service = MemoryService(provider)
    owner = principal()

    service.add(owner, [{"role": "user", "content": "hello"}], write_intent="explicit_user_request")
    service.search(owner, "hello", 7)
    service.get_all(owner, 9)

    expected_scope = MemoryService._scope(owner)
    assert provider.calls[0] == ("add", expected_scope, {"agenthub_memory_type": "semantic", "agenthub_write_intent": "explicit_user_request", "agenthub_user_confirmed": False}, True)
    assert provider.calls[1] == ("search", expected_scope, 7)
    assert provider.calls[2] == ("get_all", expected_scope, 9, None)


def test_owner_can_get_update_and_delete_memory():
    provider = FakeProvider()
    service = MemoryService(provider)
    owner = principal()
    added = service.add(owner, [{"role": "user", "content": "old value"}], write_intent="explicit_user_request")
    memory_id = added["results"][0]["id"]

    assert service.get(owner, memory_id)["memory"] == "old value"
    updated = service.update(owner, memory_id, "new value")
    assert updated["memory"] == "new value"
    assert updated["metadata"] == {"agenthub_memory_type": "semantic", "agenthub_write_intent": "explicit_user_request", "agenthub_user_confirmed": False}
    assert service.delete(owner, memory_id)["deleted"] is True
    assert memory_id not in provider.rows


@pytest.mark.parametrize("operation", ["get", "update", "delete"])
def test_other_tenant_cannot_access_memory(operation):
    provider = FakeProvider()
    service = MemoryService(provider)
    owner = principal("tenant-a", "same-user")
    attacker = principal("tenant-b", "same-user")
    memory_id = service.add(owner, [{"role": "user", "content": "private"}], write_intent="explicit_user_request")["results"][0]["id"]
    call_count_before = len(provider.calls)

    with pytest.raises(MemoryNotFound):
        if operation == "get":
            service.get(attacker, memory_id)
        elif operation == "update":
            service.update(attacker, memory_id, "tampered")
        else:
            service.delete(attacker, memory_id)

    # The unauthorized attempt must not reach update/delete.
    new_calls = provider.calls[call_count_before:]
    assert all(call[0] == "get" for call in new_calls)
    assert provider.rows[memory_id]["memory"] == "private"


def test_unknown_memory_is_not_found():
    service = MemoryService(FakeProvider())
    with pytest.raises(MemoryNotFound):
        service.delete(principal(), "does-not-exist")


def test_search_rejects_provider_result_from_another_scope():
    class LeakyProvider(FakeProvider):
        def search(self, query, *, scope, top_k):
            return {"results": [{"id": "foreign", "user_id": "someone-else", "memory": "secret"}]}

    service = MemoryService(LeakyProvider())
    with pytest.raises(RuntimeError, match="outside the requested scope"):
        service.search(principal(), "secret", 5)


def test_add_persists_source_metadata_under_agenthub_namespace():
    provider = FakeProvider()
    service = MemoryService(provider)
    source = {
        "type": "task",
        "id": "task-123",
        "message_id": "message-456",
        "skill_id": "incident-investigation",
    }

    added = service.add(
        principal(),
        [{"role": "user", "content": "Investigate consumer lag"}],
        source=source,
        write_intent="explicit_user_request",
    )
    memory_id = added["results"][0]["id"]

    assert provider.rows[memory_id]["metadata"] == {"agenthub_memory_type": "semantic", "agenthub_write_intent": "explicit_user_request", "agenthub_user_confirmed": False, "agenthub_source": source}
    assert provider.calls[0][0] == "add"
    assert provider.calls[0][2] == {"agenthub_memory_type": "semantic", "agenthub_write_intent": "explicit_user_request", "agenthub_user_confirmed": False, "agenthub_source": source}


def test_deleted_memory_disappears_from_search_and_list():
    provider = FakeProvider()
    service = MemoryService(provider)
    owner = principal()
    created = service.add(owner, [{"role": "user", "content": "Retire this memory"}], write_intent="explicit_user_request")
    memory_id = created["results"][0]["id"]

    service.delete(owner, memory_id)

    assert service.search(owner, "Retire this memory", 10)["results"] == []
    assert service.get_all(owner, 10)["results"] == []
    with pytest.raises(MemoryNotFound):
        service.get(owner, memory_id)


def test_fact_upsert_creates_then_updates_same_memory_and_appends_sources():
    provider = FakeProvider()
    lock = FakeFactLock()
    service = MemoryService(provider, fact_lock=lock)
    owner = principal()
    source_a = {"type": "conversation", "id": "conv-1"}
    source_b = {"type": "task", "id": "task-2"}

    first = service.upsert_fact(owner, "profile.backend_language", "Uses Go", source_a, write_intent="explicit_user_request")
    memory_id = first["memory"]["id"]
    assert first["action"] == "created"
    assert first["memory"]["memory"] == "Uses Go"
    assert first["memory"]["metadata"] == {
        "agenthub_fact_key": "profile.backend_language",
        "agenthub_memory_type": "semantic",
        "agenthub_write_intent": "explicit_user_request",
        "agenthub_user_confirmed": False,
        "agenthub_sources": [source_a],
    }

    second = service.upsert_fact(owner, "profile.backend_language", "Uses Python", source_b, write_intent="explicit_user_request")
    assert second["action"] == "updated"
    assert second["memory"]["id"] == memory_id
    assert second["memory"]["memory"] == "Uses Python"
    assert second["memory"]["metadata"] == {
        "agenthub_fact_key": "profile.backend_language",
        "agenthub_memory_type": "semantic",
        "agenthub_write_intent": "explicit_user_request",
        "agenthub_user_confirmed": False,
        "agenthub_sources": [source_a, source_b],
    }
    assert lock.acquired == [
        (MemoryService._scope(owner), "profile.backend_language"),
        (MemoryService._scope(owner), "profile.backend_language"),
    ]


def test_fact_upsert_deduplicates_repeated_source_references():
    provider = FakeProvider()
    service = MemoryService(provider, fact_lock=FakeFactLock())
    owner = principal()
    source = {"type": "conversation", "id": "conv-1"}

    first = service.upsert_fact(owner, "profile.language", "Uses Go", source, write_intent="explicit_user_request")
    second = service.upsert_fact(owner, "profile.language", "Uses Python", source, write_intent="explicit_user_request")

    assert first["memory"]["id"] == second["memory"]["id"]
    assert second["memory"]["metadata"]["agenthub_sources"] == [source]


def test_fact_upsert_isolated_between_tenants():
    provider = FakeProvider()
    service = MemoryService(provider, fact_lock=FakeFactLock())
    source = {"type": "manual", "id": "manual-1"}

    tenant_a = service.upsert_fact(principal("tenant-a", "shared-user"), "profile.language", "Go", source, write_intent="explicit_user_request")
    tenant_b = service.upsert_fact(principal("tenant-b", "shared-user"), "profile.language", "Python", source, write_intent="explicit_user_request")

    assert tenant_a["memory"]["id"] != tenant_b["memory"]["id"]
    assert tenant_a["memory"]["user_id"] != tenant_b["memory"]["user_id"]
    assert tenant_a["memory"]["memory"] == "Go"
    assert tenant_b["memory"]["memory"] == "Python"


def test_fact_upsert_raises_conflict_if_key_has_duplicate_records():
    provider = FakeProvider()
    service = MemoryService(provider, fact_lock=FakeFactLock())
    owner = principal()
    scope = MemoryService._scope(owner)
    for text in ("first", "second"):
        memory_id = f"duplicate-{text}"
        provider.rows[memory_id] = {
            "id": memory_id,
            "user_id": scope,
            "memory": text,
            "metadata": {"agenthub_fact_key": "project.language"},
        }

    with pytest.raises(MemoryConflict):
        service.upsert_fact(
            owner,
            "project.language",
            "third",
            {"type": "manual", "id": "manual-1"},
            write_intent="explicit_user_request",
        )


def test_fact_upsert_requires_a_distributed_lock():
    service = MemoryService(FakeProvider())
    with pytest.raises(RuntimeError, match="distributed lock"):
        service.upsert_fact(
            principal(),
            "profile.language",
            "Go",
            {"type": "manual", "id": "manual-1"},
            write_intent="explicit_user_request",
        )



def test_explicit_update_and_delete_of_fact_record_share_fact_lock():
    provider = FakeProvider()
    lock = FakeFactLock()
    service = MemoryService(provider, fact_lock=lock)
    owner = principal()
    source = {"type": "manual", "id": "manual-source"}

    created = service.upsert_fact(owner, "profile.language", "Uses Go", source, write_intent="explicit_user_request")
    memory_id = created["memory"]["id"]
    service.update(owner, memory_id, "Uses Python")
    service.delete(owner, memory_id)

    expected = (MemoryService._scope(owner), "profile.language")
    assert lock.acquired == [expected, expected, expected]
    assert memory_id not in provider.rows



def test_runtime_recommendation_is_not_persisted_before_confirmation():
    from app.memory.policy import MemoryConfirmationRequired

    provider = FakeProvider()
    service = MemoryService(provider)

    with pytest.raises(MemoryConfirmationRequired):
        service.add(
            principal(),
            [{"role": "user", "content": "The user might prefer Rust."}],
        )

    assert provider.calls == []
    assert provider.rows == {}

    added = service.add(
        principal(),
        [{"role": "user", "content": "The user prefers Rust."}],
        write_intent="runtime_recommendation",
        user_confirmed=True,
        memory_type="semantic",
    )
    assert added["results"]
    metadata = next(iter(provider.rows.values()))["metadata"]
    assert metadata["agenthub_memory_type"] == "semantic"
    assert metadata["agenthub_write_intent"] == "runtime_recommendation"
    assert metadata["agenthub_user_confirmed"] is True


@pytest.mark.parametrize(
    "content,write_intent",
    [
        ("Use the staging cluster only for this task.", "task_local"),
        ("api_key=sk-proj-123456789012345678901234", "explicit_user_request"),
        ("password: correct-horse-battery-staple", "explicit_user_request"),
    ],
)
def test_rejected_candidate_never_reaches_memory_provider(content, write_intent):
    from app.memory.policy import MemoryWriteRejected

    provider = FakeProvider()
    service = MemoryService(provider)

    with pytest.raises(MemoryWriteRejected):
        service.add(
            principal(),
            [{"role": "user", "content": content}],
            write_intent=write_intent,
            user_confirmed=True,
        )

    assert provider.calls == []
    assert provider.rows == {}


def test_fact_upsert_policy_is_checked_before_lock_or_provider():
    from app.memory.policy import MemoryConfirmationRequired

    provider = FakeProvider()
    lock = FakeFactLock()
    service = MemoryService(provider, fact_lock=lock)

    with pytest.raises(MemoryConfirmationRequired):
        service.upsert_fact(
            principal(),
            "profile.language",
            "The user may prefer Go.",
            {"type": "conversation", "id": "conv-1"},
        )

    assert lock.acquired == []
    assert provider.calls == []
