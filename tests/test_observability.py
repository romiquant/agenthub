"""Observability: OTel GenAI spans, degradation, metrics, audit APIs."""

import time
from types import SimpleNamespace
from uuid import UUID

import jwt
import pytest
from fastapi.testclient import TestClient

from app.auth import Principal
from app.channels.repository import InMemoryChannelRepository
from app.config import get_settings
from app.dependencies import get_identity_service, get_observability_service
from app.identity import IdentityService, InMemoryUserRepository
from app.main import app
from app.observability import (
    init_observability,
    shutdown_observability,
    span,
    tracing_enabled,
)
from app.observability_service import ObservabilityService
from app.runtime.repository import InMemoryTaskRepository, TaskNotFound
from app.runtime.runner import WorkerLoop
from app.runtime.tool_ledger import InMemoryToolExecutionLedger
from tests.test_agent_runtime import PRINCIPAL, make_stack

ALICE = Principal(tenant_id="acme", user_id="alice", role="member")
VIEWER = Principal(tenant_id="acme", user_id="vera", role="viewer")
OTHER = Principal(tenant_id="globex", user_id="alice", role="member")


@pytest.fixture(autouse=True)
def _reset_tracing():
    yield
    shutdown_observability()


def test_spans_emitted_with_genai_attributes():
    exporter = pytest.importorskip(
        "opentelemetry.sdk.trace.export.in_memory_span_exporter"
    ).InMemorySpanExporter()
    assert init_observability(SimpleNamespace(), exporter=exporter) is True
    assert tracing_enabled() is True

    repository, tasks, worker, ledger, github, handlers = make_stack()
    task = tasks.submit(
        PRINCIPAL,
        "code_analysis",
        {
            "goal": "Analyze the repository structure",
            "repository": "romiquant/agenthub",
            "paths": ["README.md"],
        },
    )
    loop = WorkerLoop(
        worker, handlers, "worker-a", heartbeat_interval=0.05,
        tool_ledger=ledger,
    )
    outcome = loop.run_once()
    assert outcome["status"] == "succeeded"

    spans = exporter.get_finished_spans()
    names = [item.name for item in spans]
    assert any(name.startswith("invoke_agent") for name in names)
    assert any(name.startswith("chat ") for name in names)
    assert any(name.startswith("execute_tool github.") for name in names)
    assert "verify" in names
    assert "agent_turn" in names

    # One trace per task: every span shares the invoke_agent trace id.
    root = next(s for s in spans if s.name.startswith("invoke_agent"))
    assert all(
        s.context.trace_id == root.context.trace_id for s in spans
    )
    assert root.attributes["gen_ai.operation.name"] == "invoke_agent"
    assert root.attributes["agenthub.task_id"] == task["id"]
    assert root.attributes["agenthub.tenant_id"] == PRINCIPAL.tenant_id

    chat = next(s for s in spans if s.name.startswith("chat "))
    assert chat.attributes["gen_ai.operation.name"] == "chat"
    assert chat.attributes["gen_ai.request.model"] == "fake"
    # Content capture is off by default.
    assert "gen_ai.input.messages" not in chat.attributes

    tool = next(s for s in spans if s.name.startswith("execute_tool"))
    assert tool.attributes["gen_ai.tool.name"].startswith("github.")
    assert tool.attributes["gen_ai.tool.call.id"].startswith(task["id"])
    assert tool.attributes["agenthub.tool_status"] == "succeeded"


def test_missing_keys_disable_tracing_without_error():
    settings = SimpleNamespace(
        langfuse_host="", langfuse_public_key="", langfuse_secret_key="",
        langfuse_environment="", environment="development",
        observability_capture_content=False,
    )
    assert init_observability(settings) is False
    assert tracing_enabled() is False
    # Spans become no-ops; the main flow is unaffected.
    with span("invoke_agent x", {"gen_ai.operation.name": "invoke_agent"}) as s:
        s.set_attribute("agenthub.turn", 1)


def make_observability_stack():
    task_repo = InMemoryTaskRepository()
    ledger = InMemoryToolExecutionLedger(task_repo)
    channel_repo = InMemoryChannelRepository()
    service = ObservabilityService(task_repo, ledger, channel_repo)
    return service, task_repo, ledger, channel_repo


def seed_task(task_repo, principal, state, result=None):
    task = task_repo.create_task(principal, "agent_execution", {"goal": "x"})
    row = task_repo._rows[
        (principal.tenant_id, principal.user_id, UUID(task["id"]))
    ]
    row["state"] = state
    row["result"] = result
    return task


def test_summary_aggregates_and_tenant_isolation():
    service, task_repo, ledger, channel_repo = make_observability_stack()
    done = seed_task(
        task_repo, ALICE, "SUCCEEDED",
        {"turns": 4, "denied_tool_calls": [{"tool_name": "evil"}]},
    )
    seed_task(task_repo, ALICE, "SUCCEEDED", {"turns": 2})
    seed_task(task_repo, ALICE, "FAILED")
    seed_task(task_repo, OTHER, "SUCCEEDED", {"turns": 99})

    task_id = UUID(done["id"])
    for call_id, status in (
        ("t:1", "SUCCEEDED"), ("t:2", "FAILED"), ("t:3", "UNKNOWN"),
    ):
        ledger._records[(task_id, call_id)] = {
            "id": call_id, "task_id": done["id"], "tenant_id": "acme",
            "user_id": "alice", "tool_call_id": call_id,
            "tool_name": "query_logs", "status": status,
            "started_at": "2026-12-27T00:00:00+00:00",
        }

    from datetime import datetime, timedelta, timezone

    future = datetime.now(timezone.utc) + timedelta(hours=1)
    past = datetime.now(timezone.utc) - timedelta(hours=1)
    for status, expires in (
        ("approved", future), ("rejected", future),
        ("pending", past), ("pending", future),
    ):
        approval = channel_repo.create_approval(
            ALICE, None, "hash", {}, expires
        )
        row = channel_repo.approvals[UUID(approval["id"])]
        row["status"] = status

    summary = service.summary(ALICE)
    assert summary["tasks"]["total"] == 3
    assert summary["tasks"]["success_rate"] == pytest.approx(2 / 3)
    assert summary["tasks"]["avg_turns"] == pytest.approx(3.0)
    assert summary["tasks"]["denied_tool_calls"] == 1
    assert summary["tools"]["total"] == 3
    assert summary["tools"]["error_rate"] == pytest.approx(1 / 3)
    assert summary["tools"]["unknown_rate"] == pytest.approx(1 / 3)
    assert summary["approvals"]["approved"] == 1
    assert summary["approvals"]["rejected"] == 1
    assert summary["approvals"]["expired"] == 1
    assert summary["approvals"]["pending"] == 1

    other = service.summary(OTHER)
    assert other["tasks"]["total"] == 1
    assert other["tools"]["total"] == 0
    assert other["approvals"]["total"] == 0


def test_audit_reads_cross_tenant_not_found():
    service, task_repo, ledger, _ = make_observability_stack()
    task = seed_task(task_repo, ALICE, "SUCCEEDED", {"turns": 1})
    task_id = UUID(task["id"])
    task_repo.checkpoints[task_id] = [{
        "id": 1, "task_id": task["id"], "tenant_id": "acme",
        "user_id": "alice", "attempt": 1, "sequence": 1,
        "checkpoint_type": "agent_state", "schema_version": 1,
        "payload": {"stage": "todos_updated"},
        "created_at": "2026-12-27T00:00:00+00:00",
    }]
    assert len(service.checkpoints(ALICE, task_id)) == 1
    assert service.tool_executions(ALICE, task_id) == []
    with pytest.raises(TaskNotFound):
        service.checkpoints(OTHER, task_id)
    with pytest.raises(TaskNotFound):
        service.tool_executions(OTHER, task_id)


def token_for(user_id="alice", tenant_id="acme"):
    settings = get_settings()
    return jwt.encode(
        {"sub": user_id, "tenant_id": tenant_id,
         "exp": int(time.time()) + 300},
        settings.jwt_secret,
        algorithm=settings.jwt_algorithm,
    )


def test_observability_api_roles_and_isolation():
    service, task_repo, ledger, channel_repo = make_observability_stack()
    task = seed_task(task_repo, ALICE, "SUCCEEDED", {"turns": 3})
    identity = IdentityService(InMemoryUserRepository(), channel_repo)
    identity.create_user("acme", "alice", role="member")
    identity.create_user("acme", "vera", role="viewer")
    identity.create_user("globex", "alice", role="member")
    app.dependency_overrides[get_observability_service] = lambda: service
    app.dependency_overrides[get_identity_service] = lambda: identity
    client = TestClient(app)
    try:
        headers = {"Authorization": f"Bearer {token_for()}"}
        summary = client.get("/api/v1/observability/summary", headers=headers)
        assert summary.status_code == 200
        assert summary.json()["tasks"]["total"] == 1

        checkpoints = client.get(
            f"/api/v1/tasks/{task['id']}/checkpoints", headers=headers
        )
        assert checkpoints.status_code == 200
        executions = client.get(
            f"/api/v1/tasks/{task['id']}/tool-executions", headers=headers
        )
        assert executions.status_code == 200

        viewer = {"Authorization": f"Bearer {token_for('vera')}"}
        assert client.get(
            "/api/v1/observability/summary", headers=viewer
        ).status_code == 403

        other = {"Authorization": f"Bearer {token_for(tenant_id='globex')}"}
        assert client.get(
            f"/api/v1/tasks/{task['id']}/checkpoints", headers=other
        ).status_code == 404
        assert client.get(
            f"/api/v1/tasks/{task['id']}/tool-executions", headers=other
        ).status_code == 404
    finally:
        app.dependency_overrides.pop(get_observability_service, None)
        app.dependency_overrides.pop(get_identity_service, None)
