from dataclasses import dataclass

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.config import Settings, get_settings

bearer = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class Principal:
    tenant_id: str
    user_id: str
    role: str | None = None


def get_principal(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
    settings: Settings = Depends(get_settings),
) -> Principal:
    if credentials is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Bearer token required")

    decode_options = {"require": ["sub", "tenant_id", "exp"]}
    decode_kwargs: dict[str, str] = {}
    if settings.jwt_issuer:
        decode_kwargs["issuer"] = settings.jwt_issuer
    if settings.jwt_audience:
        decode_kwargs["audience"] = settings.jwt_audience
    else:
        decode_options["verify_aud"] = False

    try:
        claims = jwt.decode(
            credentials.credentials,
            settings.jwt_secret,
            algorithms=[settings.jwt_algorithm],
            options=decode_options,
            **decode_kwargs,
        )
        tenant_id = claims["tenant_id"]
        user_id = claims["sub"]
        if not isinstance(tenant_id, str) or not isinstance(user_id, str):
            raise ValueError("Identity claims must be strings")
        if not tenant_id.strip() or not user_id.strip():
            raise ValueError("Identity claims must not be empty")
        if len(tenant_id) > 256 or len(user_id) > 256:
            raise ValueError("Identity claims are too long")
        role = claims.get("role")
        return Principal(
            tenant_id=tenant_id,
            user_id=user_id,
            role=role if isinstance(role, str) else None,
        )
    except (jwt.PyJWTError, KeyError, ValueError):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid access token") from None
