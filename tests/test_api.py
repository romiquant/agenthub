import time
from contextlib import contextmanager

import jwt
from fastapi.testclient import TestClient

from app.auth import Principal
from app.config import get_settings
from app.dependencies import get_memory_service
from app.main import app
from app.memory.lock import FactLockUnavailable
from app.memory.service import MemoryService


class ApiFactLock:
    @contextmanager
    def hold(self, scope, fact_key):
        yield


class UnavailableApiFactLock:
    @contextmanager
    def hold(self, scope, fact_key):
        raise FactLockUnavailable("lock connection unavailable")
        yield


class ApiFakeProvider:
    def __init__(self):
        self.rows = {}
        self.next_id = 1

    def add(self, messages, *, scope, metadata=None, infer=True):
        memory_id = f"api-{self.next_id}"
        self.next_id += 1
        self.rows[memory_id] = {
            "id": memory_id,
            "user_id": scope,
            "memory": messages[-1]["content"],
            "metadata": metadata or {},
        }
        return {"results": [{"id": memory_id, "event": "ADD"}]}

    def search(self, query, *, scope, top_k):
        return {"results": [row for row in self.rows.values() if row["user_id"] == scope][:top_k]}

    def get_all(self, *, scope, top_k, filters=None):
        return {
            "results": [
                row
                for row in self.rows.values()
                if row["user_id"] == scope
                and all(row.get("metadata", {}).get(key) == value for key, value in (filters or {}).items())
            ][:top_k]
        }

    def get(self, memory_id):
        return self.rows.get(memory_id)

    def update(self, memory_id, *, text, metadata=None):
        self.rows[memory_id]["memory"] = text
        if metadata:
            self.rows[memory_id]["metadata"].update(metadata)
        return {"message": "updated"}

    def delete(self, memory_id):
        del self.rows[memory_id]
        return {"deleted": True, "id": memory_id}


def token_for(user_id="alice", tenant_id="acme"):
    settings = get_settings()
    return jwt.encode(
        {"sub": user_id, "tenant_id": tenant_id, "exp": int(time.time()) + 300},
        settings.jwt_secret,
        algorithm=settings.jwt_algorithm,
    )


def test_memory_crud_api_and_tenant_isolation():
    provider = ApiFakeProvider()
    app.dependency_overrides[get_memory_service] = lambda: MemoryService(provider)
    client = TestClient(app)
    try:
        headers = {"Authorization": f"Bearer {token_for()}"}
        create = client.post(
            "/api/v1/memories",
            headers=headers,
            json={
                "messages": [{"role": "user", "content": "I use Python"}],
                "write_intent": "explicit_user_request",
                "memory_type": "semantic",
                "source": {
                    "type": "conversation",
                    "id": "conversation-123",
                    "message_id": "message-456",
                    "skill_id": "code-analysis",
                },
            },
        )
        assert create.status_code == 200
        memory_id = create.json()["results"][0]["id"]

        searched = client.post(
            "/api/v1/memories/search",
            headers=headers,
            json={"query": "Which language do I use?", "limit": 5},
        )
        assert searched.status_code == 200
        assert any(item["id"] == memory_id for item in searched.json()["results"])

        listed = client.get("/api/v1/memories?limit=10", headers=headers)
        assert listed.status_code == 200
        assert len(listed.json()["results"]) == 1

        fetched = client.get(f"/api/v1/memories/{memory_id}", headers=headers)
        assert fetched.status_code == 200
        assert fetched.json()["memory"] == "I use Python"
        assert fetched.json()["metadata"]["agenthub_memory_type"] == "semantic"
        assert fetched.json()["metadata"]["agenthub_write_intent"] == "explicit_user_request"
        assert fetched.json()["metadata"]["agenthub_source"] == {
            "type": "conversation",
            "id": "conversation-123",
            "message_id": "message-456",
            "skill_id": "code-analysis",
        }

        updated = client.patch(
            f"/api/v1/memories/{memory_id}",
            headers=headers,
            json={"text": "I use Go"},
        )
        assert updated.status_code == 200
        assert updated.json()["memory"] == "I use Go"
        assert updated.json()["metadata"]["agenthub_source"]["id"] == "conversation-123"

        other_tenant_headers = {"Authorization": f"Bearer {token_for(tenant_id='other')}"}
        hidden = client.get(f"/api/v1/memories/{memory_id}", headers=other_tenant_headers)
        assert hidden.status_code == 404

        deleted = client.delete(f"/api/v1/memories/{memory_id}", headers=headers)
        assert deleted.status_code == 200
    finally:
        app.dependency_overrides.clear()


def test_api_rejects_client_supplied_identity_fields():
    app.dependency_overrides[get_memory_service] = lambda: MemoryService(ApiFakeProvider())
    client = TestClient(app)
    try:
        response = client.post(
            "/api/v1/memories",
            headers={"Authorization": f"Bearer {token_for()}"},
            json={
                "tenant_id": "attacker",
                "messages": [{"role": "user", "content": "hello"}],
            },
        )
        assert response.status_code == 422
    finally:
        app.dependency_overrides.clear()



def test_api_rejects_unrecognized_source_fields():
    app.dependency_overrides[get_memory_service] = lambda: MemoryService(ApiFakeProvider())
    client = TestClient(app)
    try:
        response = client.post(
            "/api/v1/memories",
            headers={"Authorization": f"Bearer {token_for()}"},
            json={
                "messages": [{"role": "user", "content": "hello"}],
                "source": {
                    "type": "conversation",
                    "id": "conversation-1",
                    "user_id": "another-user",
                },
            },
        )
        assert response.status_code == 422
    finally:
        app.dependency_overrides.clear()



def test_fact_upsert_api_creates_then_updates_same_fact():
    provider = ApiFakeProvider()
    app.dependency_overrides[get_memory_service] = lambda: MemoryService(
        provider,
        fact_lock=ApiFactLock(),
    )
    client = TestClient(app)
    source_one = {"type": "conversation", "id": "conversation-1"}
    source_two = {"type": "task", "id": "task-2"}
    try:
        headers = {"Authorization": f"Bearer {token_for()}"}
        create = client.put(
            "/api/v1/memories/facts/profile.backend_language",
            headers=headers,
            json={"text": "Uses Go", "source": source_one, "write_intent": "explicit_user_request"},
        )
        assert create.status_code == 200
        created = create.json()
        assert created["action"] == "created"
        memory_id = created["memory"]["id"]

        update = client.put(
            "/api/v1/memories/facts/profile.backend_language",
            headers=headers,
            json={"text": "Uses Python", "source": source_two, "write_intent": "explicit_user_request"},
        )
        assert update.status_code == 200
        updated = update.json()
        assert updated["action"] == "updated"
        assert updated["memory"]["id"] == memory_id
        assert updated["memory"]["memory"] == "Uses Python"
        assert updated["memory"]["metadata"]["agenthub_sources"] == [source_one, source_two]
    finally:
        app.dependency_overrides.clear()


def test_fact_upsert_api_validates_fact_key_and_source():
    provider = ApiFakeProvider()
    app.dependency_overrides[get_memory_service] = lambda: MemoryService(
        provider,
        fact_lock=ApiFactLock(),
    )
    client = TestClient(app)
    try:
        headers = {"Authorization": f"Bearer {token_for()}"}
        invalid_key = client.put(
            "/api/v1/memories/facts/Invalid*Key",
            headers=headers,
            json={"text": "Uses Python", "source": {"type": "manual", "id": "manual-1"}, "write_intent": "explicit_user_request"},
        )
        assert invalid_key.status_code == 422

        missing_source = client.put(
            "/api/v1/memories/facts/profile.language",
            headers=headers,
            json={"text": "Uses Python"},
        )
        assert missing_source.status_code == 422
    finally:
        app.dependency_overrides.clear()



def test_fact_upsert_api_returns_409_for_duplicate_fact_keys():
    provider = ApiFakeProvider()
    scope = MemoryService._scope(Principal(tenant_id="acme", user_id="alice"))
    for memory_id in ("duplicate-1", "duplicate-2"):
        provider.rows[memory_id] = {
            "id": memory_id,
            "user_id": scope,
            "memory": memory_id,
            "metadata": {"agenthub_fact_key": "profile.language"},
        }
    app.dependency_overrides[get_memory_service] = lambda: MemoryService(
        provider,
        fact_lock=ApiFactLock(),
    )
    client = TestClient(app)
    try:
        response = client.put(
            "/api/v1/memories/facts/profile.language",
            headers={"Authorization": f"Bearer {token_for()}"},
            json={"text": "Uses Python", "source": {"type": "manual", "id": "manual-1"}, "write_intent": "explicit_user_request"},
        )
        assert response.status_code == 409
    finally:
        app.dependency_overrides.clear()


def test_fact_upsert_api_returns_503_when_lock_is_unavailable():
    app.dependency_overrides[get_memory_service] = lambda: MemoryService(
        ApiFakeProvider(),
        fact_lock=UnavailableApiFactLock(),
    )
    client = TestClient(app)
    try:
        response = client.put(
            "/api/v1/memories/facts/profile.language",
            headers={"Authorization": f"Bearer {token_for()}"},
            json={"text": "Uses Python", "source": {"type": "manual", "id": "manual-1"}, "write_intent": "explicit_user_request"},
        )
        assert response.status_code == 503
    finally:
        app.dependency_overrides.clear()



def test_memory_api_requires_confirmation_for_runtime_recommendations():
    provider = ApiFakeProvider()
    app.dependency_overrides[get_memory_service] = lambda: MemoryService(provider)
    client = TestClient(app)
    try:
        response = client.post(
            "/api/v1/memories",
            headers={"Authorization": f"Bearer {token_for()}"},
            json={
                "messages": [{"role": "user", "content": "The user seems to prefer Python."}],
                "write_intent": "runtime_recommendation",
                "memory_type": "semantic",
            },
        )
        assert response.status_code == 202
        assert response.json() == {
            "status": "confirmation_required",
            "reason": "runtime_recommendation_requires_user_confirmation",
            "memory_type": "semantic",
        }
        assert provider.rows == {}
    finally:
        app.dependency_overrides.clear()


def test_memory_api_rejects_task_local_and_credential_content():
    provider = ApiFakeProvider()
    app.dependency_overrides[get_memory_service] = lambda: MemoryService(provider)
    client = TestClient(app)
    headers = {"Authorization": f"Bearer {token_for()}"}
    try:
        task_local = client.post(
            "/api/v1/memories",
            headers=headers,
            json={
                "messages": [{"role": "user", "content": "Use staging for this task only."}],
                "write_intent": "task_local",
                "user_confirmed": True,
            },
        )
        assert task_local.status_code == 422
        assert task_local.json()["detail"] == "task_local_context_belongs_in_runtime_checkpoint"

        credential = client.post(
            "/api/v1/memories",
            headers=headers,
            json={
                "messages": [{"role": "user", "content": "api_key=sk-proj-123456789012345678901234"}],
                "write_intent": "explicit_user_request",
            },
        )
        assert credential.status_code == 422
        assert credential.json()["detail"] == "credential_like_content_not_allowed"
        assert provider.rows == {}
    finally:
        app.dependency_overrides.clear()


def test_confirmed_memory_recommendation_persists_memory_type():
    provider = ApiFakeProvider()
    app.dependency_overrides[get_memory_service] = lambda: MemoryService(provider)
    client = TestClient(app)
    try:
        response = client.post(
            "/api/v1/memories",
            headers={"Authorization": f"Bearer {token_for()}"},
            json={
                "messages": [{"role": "user", "content": "The user's recurring workflow is weekly planning."}],
                "write_intent": "runtime_recommendation",
                "user_confirmed": True,
                "memory_type": "procedural",
            },
        )
        assert response.status_code == 200
        memory_id = response.json()["results"][0]["id"]
        assert provider.rows[memory_id]["metadata"]["agenthub_memory_type"] == "procedural"
        assert provider.rows[memory_id]["metadata"]["agenthub_user_confirmed"] is True
    finally:
        app.dependency_overrides.clear()
