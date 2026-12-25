from app.auth import Principal
from app.memory.service import MemoryNotFound, MemoryService


class FakeProvider:
    def __init__(self):
        self.scopes = []
        self.rows = {"id-1": "old"}

    def add(self, messages, *, scope):
        self.scopes.append(scope)
        return {"ok": True}

    def search(self, query, *, scope, limit):
        self.scopes.append(scope)
        return {"results": []}

    def get_all(self, *, scope):
        self.scopes.append(scope)
        return {"results": [{"id": key, "memory": value} for key, value in self.rows.items()]}

    def update(self, memory_id, data, *, scope):
        self.scopes.append(scope)
        if memory_id not in {row["id"] for row in self.get_all(scope=scope)["results"]}:
            raise KeyError(memory_id)
        self.rows[memory_id] = data
        return {"ok": True}

    def delete(self, memory_id, *, scope):
        self.scopes.append(scope)
        if memory_id not in {row["id"] for row in self.get_all(scope=scope)["results"]}:
            raise KeyError(memory_id)
        del self.rows[memory_id]
        return {"ok": True}


def test_scope_contains_tenant_and_user():
    provider = FakeProvider()
    service = MemoryService(provider)
    service.add(Principal(tenant_id="t1", user_id="u1"), [{"role": "user", "content": "hello"}])
    service.add(Principal(tenant_id="t2", user_id="u1"), [{"role": "user", "content": "hello"}])
    assert provider.scopes[0] == "tenant:t1:user:u1"
    assert provider.scopes[1] == "tenant:t2:user:u1"


def test_update_and_delete_are_scoped():
    service = MemoryService(FakeProvider())
    principal = Principal(tenant_id="t1", user_id="u1")
    assert service.update(principal, "id-1", "new") == {"ok": True}
    assert service.delete(principal, "id-1") == {"ok": True}


def test_unknown_memory_is_not_found():
    service = MemoryService(FakeProvider())
    try:
        service.delete(Principal(tenant_id="t1", user_id="u1"), "missing")
    except MemoryNotFound:
        pass
    else:
        raise AssertionError("expected MemoryNotFound")
