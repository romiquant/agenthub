"""Identity layer: users, roles, binding codes, Web API enforcement."""

import time
from datetime import timedelta

import jwt
import pytest
from fastapi.testclient import TestClient

from app.auth import Principal
from app.channels.repository import InMemoryChannelRepository
from app.channels.service import ConversationService, PermissionDenied
from app.config import get_settings
from app.dependencies import get_conversation_service, get_identity_service
from app.identity import (
    BindingConflict,
    IdentityError,
    IdentityService,
    InMemoryUserRepository,
)
from app.main import app
from app.runtime.repository import InMemoryTaskRepository
from app.runtime.service import TaskService

ALICE = Principal(tenant_id="acme", user_id="alice", role="member")
ADMIN = Principal(tenant_id="acme", user_id="root", role="admin")
VIEWER = Principal(tenant_id="acme", user_id="vera", role="viewer")


def make_identity(auto_provision=False, ttl=timedelta(minutes=10)):
    channels = InMemoryChannelRepository()
    identity = IdentityService(
        InMemoryUserRepository(), channels,
        auto_provision=auto_provision, binding_code_ttl=ttl,
    )
    return identity, channels


def test_user_crud_and_role_from_record_not_claim():
    identity, _ = make_identity()
    created = identity.create_user("acme", "alice", "Alice", role="member")
    assert created["created"] is True
    again = identity.create_user("acme", "alice", role="admin")
    assert again["created"] is False
    assert again["role"] == "member"  # no silent privilege escalation
    # JWT claiming admin does not override the stored role.
    resolved = identity.resolve_principal(
        Principal(tenant_id="acme", user_id="alice", role="admin")
    )
    assert resolved.role == "member"
    updated = identity.update_user("acme", "alice", {"role": "viewer"})
    assert updated["role"] == "viewer"
    assert [u["id"] for u in identity.list_users("acme")] == ["alice"]
    with pytest.raises(IdentityError):
        identity.create_user("acme", "mallory", role="superuser")


def test_unknown_and_disabled_users_refused():
    identity, _ = make_identity()
    with pytest.raises(IdentityError) as exc:
        identity.resolve_principal(Principal(tenant_id="acme", user_id="ghost"))
    assert exc.value.reason == "unknown_user"

    identity.create_user("acme", "alice")
    identity.update_user("acme", "alice", {"status": "disabled"})
    with pytest.raises(IdentityError) as exc:
        identity.resolve_principal(ALICE)
    assert exc.value.reason == "user_disabled"


def test_auto_provision_dev_only():
    identity, _ = make_identity(auto_provision=True)
    resolved = identity.resolve_principal(
        Principal(tenant_id="acme", user_id="dev", role="admin")
    )
    assert resolved.role == "admin"
    assert identity.get_user("acme", "dev")["status"] == "active"


def test_viewer_is_read_only():
    channels = InMemoryChannelRepository()
    service = ConversationService(
        channels, TaskService(InMemoryTaskRepository()),
        poll_interval_seconds=0,
    )
    conversation = service.create_conversation(ALICE)
    from uuid import UUID

    cid = UUID(conversation["id"])
    vera_view = Principal(tenant_id="acme", user_id="alice", role="viewer")
    with pytest.raises(PermissionDenied):
        service.create_conversation(VIEWER)
    with pytest.raises(PermissionDenied):
        service.post_message(vera_view, cid, "hi")
    approval = service.create_approval(ALICE, cid, {})
    from app.channels.service import ApprovalRejected

    with pytest.raises(ApprovalRejected):
        service.decide_approval(
            vera_view, UUID(approval["id"]), approval["token"], "approved"
        )
    # Reads still work for the owner identity.
    assert service.history(vera_view, cid) == []


def test_binding_code_full_path():
    identity, _ = make_identity()
    identity.create_user("acme", "alice", role="member")
    issued = identity.issue_binding_code(ALICE)
    assert issued["code"].startswith("AH-")
    principal = identity.bind_with_code("feishu", "ou_alice", issued["code"])
    assert principal.user_id == "alice"
    assert principal.role == "member"
    assert identity.resolve_channel_identity("feishu", "ou_alice") == principal
    assert identity.list_bindings(ALICE)[0]["external_id"] == "ou_alice"
    # Single use: replay refuses.
    with pytest.raises(IdentityError):
        identity.bind_with_code("feishu", "ou_other", issued["code"])
    # Unbind only by owner.
    assert identity.unbind(
        Principal(tenant_id="acme", user_id="bob"), "feishu", "ou_alice"
    ) is False
    assert identity.unbind(ALICE, "feishu", "ou_alice") is True
    assert identity.resolve_channel_identity("feishu", "ou_alice") is None


def test_binding_code_expired_and_conflict():
    identity, _ = make_identity(ttl=timedelta(seconds=-1))
    identity.create_user("acme", "alice")
    issued = identity.issue_binding_code(ALICE)
    with pytest.raises(IdentityError) as exc:
        identity.bind_with_code("feishu", "ou_alice", issued["code"])
    assert exc.value.reason == "invalid_binding_code"

    identity, _ = make_identity()
    identity.create_user("acme", "alice")
    identity.create_user("acme", "bob")
    identity.admin_bind("acme", "alice", "feishu", "ou_shared")
    bob = Principal(tenant_id="acme", user_id="bob", role="member")
    issued = identity.issue_binding_code(bob)
    with pytest.raises(BindingConflict):
        identity.bind_with_code("feishu", "ou_shared", issued["code"])
    with pytest.raises(BindingConflict):
        identity.admin_bind("acme", "bob", "feishu", "ou_shared")
    # Same-user rebind is idempotent, not a conflict.
    identity.admin_bind("acme", "alice", "feishu", "ou_shared")


def test_disabled_user_channel_identity_refused():
    identity, _ = make_identity()
    identity.create_user("acme", "alice")
    identity.admin_bind("acme", "alice", "feishu", "ou_alice")
    identity.update_user("acme", "alice", {"status": "disabled"})
    assert identity.resolve_channel_identity("feishu", "ou_alice") is None


def token_for(user_id, tenant_id="acme"):
    settings = get_settings()
    return jwt.encode(
        {"sub": user_id, "tenant_id": tenant_id, "exp": int(time.time()) + 300},
        settings.jwt_secret, algorithm=settings.jwt_algorithm,
    )


def test_web_api_identity_enforcement_and_bootstrap():
    channels = InMemoryChannelRepository()
    identity = IdentityService(InMemoryUserRepository(), channels)
    conversations = ConversationService(
        channels, TaskService(InMemoryTaskRepository()),
        poll_interval_seconds=0,
    )
    app.dependency_overrides[get_identity_service] = lambda: identity
    app.dependency_overrides[get_conversation_service] = lambda: conversations
    client = TestClient(app)
    root = {"Authorization": f"Bearer {token_for('root')}"}
    alice = {"Authorization": f"Bearer {token_for('alice')}"}
    try:
        # No identity, no conversation.
        assert client.get("/api/v1/conversations").status_code == 401
        assert client.get("/api/v1/conversations",
                          headers=alice).status_code == 403
        # Bootstrap: first caller creates own admin record only.
        assert client.post("/api/v1/users", headers=root, json={
            "user_id": "someone-else", "role": "admin",
        }).status_code == 403
        created = client.post("/api/v1/users", headers=root, json={
            "user_id": "root", "display_name": "Root", "role": "admin",
        })
        assert created.status_code == 200
        # Admin provisions alice (viewer) and vera checks.
        assert client.post("/api/v1/users", headers=root, json={
            "user_id": "alice", "role": "viewer",
        }).status_code == 200
        me = client.get("/api/v1/users/me", headers=alice)
        assert me.json()["role"] == "viewer"
        # Viewer read-only over HTTP.
        assert client.post("/api/v1/conversations", headers=alice,
                           json={"channel": "web"}).status_code == 403
        assert client.get("/api/v1/conversations",
                          headers=alice).status_code == 200
        # Non-admin cannot manage users.
        assert client.get("/api/v1/users", headers=alice).status_code == 403
        # Binding code flow over HTTP.
        identity.update_user("acme", "alice", {"role": "member"})
        issued = client.post("/api/v1/bindings/code", headers=alice,
                             json={"channel": "feishu"}).json()
        bound = client.post("/api/v1/bindings/feishu", json={
            "external_id": "ou_alice", "code": issued["code"],
        })
        assert bound.status_code == 200
        assert bound.json()["user_id"] == "alice"
        bindings = client.get("/api/v1/bindings", headers=alice).json()
        assert bindings["bindings"][0]["external_id"] == "ou_alice"
        assert client.delete(
            "/api/v1/bindings/feishu/ou_alice", headers=alice
        ).status_code == 200
        # Disabled user refused everywhere.
        client.patch("/api/v1/users/alice", headers=root,
                     json={"status": "disabled"})
        assert client.get("/api/v1/conversations",
                          headers=alice).status_code == 403
    finally:
        app.dependency_overrides.pop(get_identity_service, None)
        app.dependency_overrides.pop(get_conversation_service, None)
