import time

import jwt
from fastapi.testclient import TestClient

from app.auth import get_principal
from app.config import get_settings
from app.main import app


def test_auth_rejects_missing_token():
    client = TestClient(app)
    response = client.get("/api/v1/memories")
    assert response.status_code == 401


def test_principal_uses_signed_claims():
    settings = get_settings()
    token = jwt.encode(
        {"sub": "alice", "tenant_id": "acme", "exp": int(time.time()) + 60},
        settings.jwt_secret,
        algorithm=settings.jwt_algorithm,
    )
    from fastapi.security import HTTPAuthorizationCredentials

    principal = get_principal(HTTPAuthorizationCredentials(scheme="Bearer", credentials=token), settings)
    assert principal.user_id == "alice"
    assert principal.tenant_id == "acme"
