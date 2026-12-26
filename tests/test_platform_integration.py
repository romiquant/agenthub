"""Integration: knowledge API and MCP-over-ledger execution."""

import threading
import time
from uuid import UUID

import jwt
import pytest
from fastapi.testclient import TestClient

from app.auth import Principal
from app.config import get_settings
from app.connectors.base import ToolDefinition, ToolPermission, ToolSideEffect
from app.connectors.factory import ConnectorRuntime
from app.connectors.github import GitHubArguments
from app.connectors.registry import ConnectorRegistry
from app.dependencies import get_knowledge_service
from app.main import app
from app.mcp.integration import make_worker_mcp_server
from app.rag.embeddings import HashEmbeddingProvider
from app.rag.service import KnowledgeService
from app.runtime.repository import InMemoryTaskRepository
from app.runtime.runner import WorkerExecutionContext
from app.runtime.service import TaskService
from app.runtime.tool_ledger import InMemoryToolExecutionLedger
from app.runtime.worker import WorkerService

PRINCIPAL = Principal(tenant_id="integration-tenant", user_id="integration-user")


def auth_headers(tenant="integration-tenant", user="integration-user"):
    settings = get_settings()
    token = jwt.encode(
        {
            "sub": user,
            "tenant_id": tenant,
            "exp": int(time.time()) + 3600,
        },
        settings.jwt_secret,
        algorithm="HS256",
    )
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture()
def client():
    service = KnowledgeService(embedding_provider=HashEmbeddingProvider())
    app.dependency_overrides[get_knowledge_service] = lambda: service
    try:
        yield TestClient(app, raise_server_exceptions=False)
    finally:
        app.dependency_overrides.pop(get_knowledge_service, None)


def test_knowledge_api_ingest_search_answer_and_acl(client):
    headers = auth_headers()
    response = client.post(
        "/api/v1/knowledge/documents",
        headers=headers,
        json={
            "document_id": "lease-doc",
            "title": "Lease fencing",
            "text": "Fencing tokens stop stale workers from writing after lease expiry.",
            "visibility": "private",
        },
    )
    assert response.status_code == 200, response.text

    search = client.post(
        "/api/v1/knowledge/search",
        headers=headers,
        json={"query": "fencing token stale worker lease"},
    )
    assert search.status_code == 200
    body = search.json()
    assert body["refused"] is False
    assert body["results"][0]["document_id"] == "lease-doc"
    assert body["results"][0]["citation"]

    answer = client.post(
        "/api/v1/knowledge/answer",
        headers=headers,
        json={"query": "fencing token stale worker"},
    )
    assert answer.status_code == 200
    assert answer.json()["citations"]

    # Another tenant cannot see the private document.
    other = client.post(
        "/api/v1/knowledge/search",
        headers=auth_headers(tenant="other-tenant", user="other-user"),
        json={"query": "fencing token stale worker lease"},
    )
    assert other.json()["results"] == []

    deleted = client.delete(
        "/api/v1/knowledge/documents/lease-doc", headers=headers
    )
    assert deleted.status_code == 200


def test_knowledge_api_rejects_credential_content(client):
    response = client.post(
        "/api/v1/knowledge/documents",
        headers=auth_headers(),
        json={
            "document_id": "secret-doc",
            "title": "Secrets",
            "text": "api_key = sk-1234567890abcdefghijklmnopqrstuv",
            "visibility": "private",
        },
    )
    assert response.status_code == 422


class CountingGitHub:
    def __init__(self):
        self.calls = 0

    def invoke(self, arguments, context):
        self.calls += 1
        return {"full_name": arguments.repository, "default_branch": "main"}


def test_mcp_server_executes_through_ledger_with_idempotency():
    repository = InMemoryTaskRepository()
    tasks = TaskService(repository)
    worker = WorkerService(repository, lease_seconds=30)
    ledger = InMemoryToolExecutionLedger(repository)
    github = CountingGitHub()
    registry = ConnectorRegistry()
    registry.register_tool(
        ToolDefinition(
            name="github.get_repository",
            connector="github",
            description="repo",
            arguments_model=GitHubArguments,
            permission=ToolPermission.READ,
            side_effect=ToolSideEffect.READ_ONLY,
        ),
        github,
    )
    connector_runtime = ConnectorRuntime(registry=registry, connectors=[github])
    task = tasks.submit(PRINCIPAL, "mcp_session", {})
    claimed = worker.claim_next("mcp-worker")
    context = WorkerExecutionContext(
        worker,
        "mcp-worker",
        claimed,
        threading.Event(),
        threading.Event(),
        ledger,
        None,
    )
    server = make_worker_mcp_server(connector_runtime, context)

    init = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2025-03-26", "capabilities": {}},
        }
    )
    assert init["result"]["protocolVersion"] == "2025-03-26"
    listed = server.handle_message(
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}
    )
    assert [tool["name"] for tool in listed["result"]["tools"]] == [
        "github.get_repository"
    ]

    call = {
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {
            "name": "github.get_repository",
            "arguments": {"repository": "romiquant/agenthub"},
        },
    }
    first = server.handle_message(call)
    assert first["result"]["isError"] is False
    assert first["result"]["structuredContent"]["full_name"] == "romiquant/agenthub"
    # Same MCP call retried: ledger returns the cached result, no re-dispatch.
    second = server.handle_message(call)
    assert second["result"]["isError"] is False
    assert github.calls == 1
    assert UUID(task["id"])  # task exists in repository
