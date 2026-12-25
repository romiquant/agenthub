import time

import jwt
from fastapi.testclient import TestClient

from app.config import get_settings
from app.dependencies import get_memory_service
from app.main import app
from app.memory.service import MemoryService


class ApiFakeProvider:
    def __init__(self):
        self.rows = {}
        self.next_id = 1

    def add(self, messages, *, scope, metadata=None):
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

    def get_all(self, *, scope, top_k):
        return {"results": [row for row in self.rows.values() if row["user_id"] == scope][:top_k]}

    def get(self, memory_id):
        return self.rows.get(memory_id)

    def update(self, memory_id, *, text):
        self.rows[memory_id]["memory"] = text
        return self.rows[memory_id]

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
