import time

import jwt
from fastapi.testclient import TestClient

from app.config import get_settings
from app.dependencies import get_task_service
from app.main import app
from app.runtime.repository import InMemoryTaskRepository
from app.runtime.service import TaskService


def token_for(user_id="alice", tenant_id="acme"):
    settings = get_settings()
    return jwt.encode(
        {"sub": user_id, "tenant_id": tenant_id, "exp": int(time.time()) + 300},
        settings.jwt_secret,
        algorithm=settings.jwt_algorithm,
    )


def test_task_submit_get_cancel_api_and_tenant_isolation():
    service = TaskService(InMemoryTaskRepository())
    app.dependency_overrides[get_task_service] = lambda: service
    client = TestClient(app)
    try:
        headers = {"Authorization": f"Bearer {token_for()}"}
        created = client.post(
            "/api/v1/tasks",
            headers=headers,
            json={
                "task_type": "skill_execution",
                "input": {
                    "skill_id": "incident-investigation",
                    "prompt": "Investigate consumer lag",
                },
            },
        )
        assert created.status_code == 202
        task = created.json()
        assert task["state"] == "PENDING"
        assert task["version"] == 0

        fetched = client.get(f"/api/v1/tasks/{task['id']}", headers=headers)
        assert fetched.status_code == 200
        assert fetched.json()["id"] == task["id"]

        other_tenant = {"Authorization": f"Bearer {token_for(tenant_id='other')}"}
        hidden = client.get(f"/api/v1/tasks/{task['id']}", headers=other_tenant)
        assert hidden.status_code == 404

        cancelled = client.post(f"/api/v1/tasks/{task['id']}/cancel", headers=headers)
        assert cancelled.status_code == 200
        assert cancelled.json()["state"] == "CANCELLED"

        repeated = client.post(f"/api/v1/tasks/{task['id']}/cancel", headers=headers)
        assert repeated.status_code == 200
        assert repeated.json()["version"] == 1
    finally:
        app.dependency_overrides.clear()


def test_task_api_rejects_client_supplied_identity_and_invalid_task_type():
    app.dependency_overrides[get_task_service] = lambda: TaskService(InMemoryTaskRepository())
    client = TestClient(app)
    headers = {"Authorization": f"Bearer {token_for()}"}
    try:
        identity = client.post(
            "/api/v1/tasks",
            headers=headers,
            json={
                "tenant_id": "attacker",
                "task_type": "skill_execution",
                "input": {},
            },
        )
        assert identity.status_code == 422

        invalid_type = client.post(
            "/api/v1/tasks",
            headers=headers,
            json={"task_type": "Bad Type!", "input": {}},
        )
        assert invalid_type.status_code == 422
    finally:
        app.dependency_overrides.clear()
