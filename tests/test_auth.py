import time

import jwt
import pytest
from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials
from fastapi.testclient import TestClient

from app.auth import get_principal
from app.config import get_settings
from app.dependencies import get_memory_service
from app.main import app


def make_token(claims):
    settings = get_settings()
    return jwt.encode(claims, settings.jwt_secret, algorithm=settings.jwt_algorithm)


def test_auth_rejects_missing_token():
    app.dependency_overrides[get_memory_service] = lambda: None
    try:
        response = TestClient(app).get("/api/v1/memories")
        assert response.status_code == 401
    finally:
        app.dependency_overrides.clear()


def test_principal_uses_signed_claims():
    settings = get_settings()
    token = make_token(
        {"sub": "alice", "tenant_id": "acme", "exp": int(time.time()) + 60}
    )
    principal = get_principal(
        HTTPAuthorizationCredentials(scheme="Bearer", credentials=token),
        settings,
    )
    assert principal.user_id == "alice"
    assert principal.tenant_id == "acme"


@pytest.mark.parametrize(
    "claims",
    [
        {"sub": "alice", "exp": int(time.time()) + 60},
        {"sub": "", "tenant_id": "acme", "exp": int(time.time()) + 60},
        {"sub": "alice", "tenant_id": "x" * 257, "exp": int(time.time()) + 60},
        {"sub": "alice", "tenant_id": "acme", "exp": int(time.time()) - 1},
    ],
)
def test_principal_rejects_invalid_identity_claims(claims):
    settings = get_settings()
    token = make_token(claims)
    with pytest.raises(HTTPException) as error:
        get_principal(
            HTTPAuthorizationCredentials(scheme="Bearer", credentials=token),
            settings,
        )
    assert error.value.status_code == 401
