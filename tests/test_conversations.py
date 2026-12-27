"""Channel layer phase 1: conversations, approvals, SSE, Web API."""

import time
from datetime import timedelta
from uuid import UUID

import jwt
import pytest
from fastapi.testclient import TestClient

from app.auth import Principal
from app.channels.repository import (
    ConversationNotFound,
    InMemoryChannelRepository,
)
from app.channels.service import ApprovalRejected, ConversationService
from app.config import get_settings
from app.dependencies import get_conversation_service, get_identity_service
from app.identity import IdentityService, InMemoryUserRepository
from app.main import app
from app.runtime.repository import InMemoryTaskRepository
from app.runtime.service import TaskService

ALICE = Principal(tenant_id="acme", user_id="alice")
BOB = Principal(tenant_id="acme", user_id="bob")
OTHER_TENANT = Principal(tenant_id="globex", user_id="alice")


def make_service():
    channel_repo = InMemoryChannelRepository()
    task_repo = InMemoryTaskRepository()
    service = ConversationService(
        channel_repo, TaskService(task_repo), poll_interval_seconds=0
    )
    return service, channel_repo, task_repo


def finish_task(task_repo, principal, task_id, summary="排查结论"):
    row = task_repo._rows[(principal.tenant_id, principal.user_id, UUID(task_id))]
    row["state"] = "SUCCEEDED"
    row["result"] = {
        "summary": summary,
        "findings": ["consumer 正常"],
        "tool_calls": [
            {"tool_call_id": f"{task_id}:turn-1", "tool_name": "query_logs"}
        ],
    }


def test_conversation_tenant_isolation():
    service, _, _ = make_service()
    conversation = service.create_conversation(ALICE, title="排查")
    assert service.history(ALICE, UUID(conversation["id"])) == []
    for intruder in (BOB, OTHER_TENANT):
        with pytest.raises(ConversationNotFound):
            service.history(intruder, UUID(conversation["id"]))
        with pytest.raises(ConversationNotFound):
            service.post_message(intruder, UUID(conversation["id"]), "hi")
    assert service.list_conversations(BOB) == []


def test_post_message_creates_task_and_dedups_redelivery():
    service, _, task_repo = make_service()
    conversation = service.create_conversation(ALICE)
    cid = UUID(conversation["id"])
    first = service.post_message(ALICE, cid, "consumer 挂了吗",
                                 channel_message_id="feishu-msg-1")
    assert first["deduplicated"] is False
    assert first["task"]["state"] == "PENDING"
    assert first["task"]["input"]["goal"] == "consumer 挂了吗"
    again = service.post_message(ALICE, cid, "consumer 挂了吗",
                                 channel_message_id="feishu-msg-1")
    assert again["deduplicated"] is True
    assert again["task"] is None
    assert len(task_repo._rows) == 1
    assert len(service.history(ALICE, cid)) == 1


def test_assistant_reply_written_back_once():
    service, _, task_repo = make_service()
    conversation = service.create_conversation(ALICE)
    cid = UUID(conversation["id"])
    posted = service.post_message(ALICE, cid, "查一下")
    task_id = UUID(posted["task"]["id"])
    assert service.sync_task_result(ALICE, cid, task_id) is None
    finish_task(task_repo, ALICE, posted["task"]["id"])
    message = service.sync_task_result(ALICE, cid, task_id)
    assert message["role"] == "assistant"
    assert "排查结论" in message["content"]
    service.sync_task_result(ALICE, cid, task_id)
    roles = [m["role"] for m in service.history(ALICE, cid)]
    assert roles == ["user", "assistant"]


def test_approval_happy_path_and_single_use():
    service, _, _ = make_service()
    conversation = service.create_conversation(ALICE)
    approval = service.create_approval(
        ALICE, UUID(conversation["id"]), {"diff": "..."},
        initiator_external_id="ou_alice",
    )
    assert "token_hash" not in approval
    decided = service.decide_approval(
        ALICE, UUID(approval["id"]), approval["token"], "approved",
        actor_external_id="ou_alice",
    )
    assert decided["status"] == "approved"
    with pytest.raises(ApprovalRejected):
        service.decide_approval(
            ALICE, UUID(approval["id"]), approval["token"], "approved",
            actor_external_id="ou_alice",
        )
    consumed = service.consume_approval(ALICE, UUID(approval["id"]))
    assert consumed["status"] == "consumed"
    with pytest.raises(ApprovalRejected):
        service.consume_approval(ALICE, UUID(approval["id"]))


def test_approval_fail_closed_paths():
    service, _, _ = make_service()
    conversation = service.create_conversation(ALICE)
    cid = UUID(conversation["id"])

    wrong_token = service.create_approval(ALICE, cid, {})
    with pytest.raises(ApprovalRejected) as exc:
        service.decide_approval(ALICE, UUID(wrong_token["id"]), "nope", "approved")
    assert exc.value.reason == "invalid_token"

    not_initiator = service.create_approval(
        ALICE, cid, {}, initiator_external_id="ou_alice"
    )
    with pytest.raises(ApprovalRejected) as exc:
        service.decide_approval(
            ALICE, UUID(not_initiator["id"]), not_initiator["token"],
            "approved", actor_external_id="ou_mallory",
        )
    assert exc.value.reason == "not_initiator"

    expired = service.create_approval(
        ALICE, cid, {}, ttl=timedelta(seconds=-1)
    )
    with pytest.raises(ApprovalRejected) as exc:
        service.decide_approval(
            ALICE, UUID(expired["id"]), expired["token"], "approved"
        )
    assert exc.value.reason == "expired"

    rejected = service.create_approval(ALICE, cid, {})
    decided = service.decide_approval(
        ALICE, UUID(rejected["id"]), rejected["token"], "rejected"
    )
    assert decided["status"] == "rejected"
    with pytest.raises(ApprovalRejected):
        service.consume_approval(ALICE, UUID(rejected["id"]))


def test_sse_event_sequence_and_resume():
    service, _, task_repo = make_service()
    conversation = service.create_conversation(ALICE)
    cid = UUID(conversation["id"])
    posted = service.post_message(ALICE, cid, "查一下")
    task_id = UUID(posted["task"]["id"])
    service.create_approval(ALICE, cid, {"diff": "..."})
    finish_task(task_repo, ALICE, posted["task"]["id"])

    events = list(service.events(ALICE, cid, task_id=task_id))
    kinds = [event["event"] for event in events]
    assert kinds == [
        "approval_required", "tool_start", "tool_end", "token", "done",
    ]
    # Resume after done: nothing re-sent, in particular no second done.
    resumed = list(service.events(
        ALICE, cid, task_id=task_id, since=f"done:{task_id}"
    ))
    assert resumed == []
    # Resume mid-stream skips up to the given id.
    tail = list(service.events(
        ALICE, cid, task_id=task_id, since=f"tool:{task_id}:turn-1:start"
    ))
    assert [event["event"] for event in tail] == ["tool_end", "token", "done"]


def token_for(user_id="alice", tenant_id="acme"):
    settings = get_settings()
    return jwt.encode(
        {"sub": user_id, "tenant_id": tenant_id, "exp": int(time.time()) + 300},
        settings.jwt_secret,
        algorithm=settings.jwt_algorithm,
    )


def test_web_api_conversations_messages_events_approvals():
    service, channel_repo, task_repo = make_service()
    identity = IdentityService(InMemoryUserRepository(), channel_repo)
    identity.create_user("acme", "alice", role="member")
    identity.create_user("globex", "alice", role="member")
    app.dependency_overrides[get_conversation_service] = lambda: service
    app.dependency_overrides[get_identity_service] = lambda: identity
    client = TestClient(app)
    headers = {"Authorization": f"Bearer {token_for()}"}
    try:
        created = client.post("/api/v1/conversations", headers=headers,
                              json={"channel": "web", "title": "排查"})
        assert created.status_code == 200
        cid = created.json()["id"]

        posted = client.post(f"/api/v1/conversations/{cid}/messages",
                             headers=headers, json={"content": "查一下"})
        assert posted.status_code == 202
        task_id = posted.json()["task"]["id"]
        finish_task(task_repo, ALICE, task_id)

        history = client.get(f"/api/v1/conversations/{cid}/messages",
                             headers=headers)
        assert [m["role"] for m in history.json()["messages"]] == ["user"]

        with client.stream(
            "GET", f"/api/v1/conversations/{cid}/events",
            headers=headers, params={"task_id": task_id},
        ) as response:
            assert response.status_code == 200
            body = "".join(response.iter_text())
        assert "event: tool_start" in body
        assert "event: token" in body
        assert "event: done" in body

        history = client.get(f"/api/v1/conversations/{cid}/messages",
                             headers=headers)
        assert [m["role"] for m in history.json()["messages"]] == [
            "user", "assistant",
        ]

        approval = client.post(
            "/api/v1/approvals", headers=headers,
            json={"conversation_id": cid, "proposal": {"diff": "..."}},
        ).json()
        bad = client.post(
            f"/api/v1/approvals/{approval['id']}/decision", headers=headers,
            json={"token": "wrong", "decision": "approved"},
        )
        assert bad.status_code == 409
        ok = client.post(
            f"/api/v1/approvals/{approval['id']}/decision", headers=headers,
            json={"token": approval["token"], "decision": "approved"},
        )
        assert ok.status_code == 200
        assert ok.json()["status"] == "approved"

        # Cross-tenant conversation access is 404, not 403.
        other = {"Authorization": f"Bearer {token_for(tenant_id='globex')}"}
        assert client.get(f"/api/v1/conversations/{cid}/messages",
                          headers=other).status_code == 404
    finally:
        app.dependency_overrides.pop(get_conversation_service, None)
        app.dependency_overrides.pop(get_identity_service, None)
