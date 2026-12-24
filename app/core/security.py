"""Lightweight HMAC-SHA256 JWT authentication and RBAC for SentinelAI."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from enum import Enum
from typing import Optional

from fastapi import Depends, HTTPException, Request, status
from pydantic import BaseModel

from app.core.config import Settings


class UserRole(str, Enum):
    REPORTER = "reporter"
    OPERATOR = "operator"
    COMMANDER = "commander"
    ADMIN = "admin"


class AuthenticatedUser(BaseModel):
    email: str
    name: str
    role: UserRole


class LoginRequest(BaseModel):
    email: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: AuthenticatedUser


# Built-in demo directory (passwords hashed with SHA-256 for demo simplicity)
_DEMO_USERS: dict[str, dict[str, str]] = {
    "commander@sentinelai.local": {
        "name": "Incident Commander",
        "role": UserRole.COMMANDER.value,
        "password_hash": hashlib.sha256(b"commander123").hexdigest(),
    },
    "operator@sentinelai.local": {
        "name": "SRE Operator",
        "role": UserRole.OPERATOR.value,
        "password_hash": hashlib.sha256(b"operator123").hexdigest(),
    },
    "reporter@sentinelai.local": {
        "name": "Staff Reporter",
        "role": UserRole.REPORTER.value,
        "password_hash": hashlib.sha256(b"reporter123").hexdigest(),
    },
    "admin@sentinelai.local": {
        "name": "Security Admin",
        "role": UserRole.ADMIN.value,
        "password_hash": hashlib.sha256(b"admin123").hexdigest(),
    },
}


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + padding)


def create_access_token(
    user: AuthenticatedUser, secret: str, expires_in_seconds: int = 86400
) -> str:
    header = _b64url_encode(json.dumps({"alg": "HS256", "typ": "JWT"}).encode("utf-8"))
    payload = _b64url_encode(
        json.dumps(
            {
                "sub": user.email,
                "name": user.name,
                "role": user.role.value,
                "exp": int(time.time()) + expires_in_seconds,
            }
        ).encode("utf-8")
    )
    signing_input = f"{header}.{payload}".encode("ascii")
    sig = _b64url_encode(hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest())
    return f"{header}.{payload}.{sig}"


def decode_access_token(token: str, secret: str) -> Optional[AuthenticatedUser]:
    try:
        parts = token.split(".")
        if len(parts) != 3:
            return None
        header_b64, payload_b64, sig_b64 = parts
        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        expected_sig = _b64url_encode(
            hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
        )
        if not hmac.compare_digest(sig_b64, expected_sig):
            return None
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        if payload.get("exp", 0) < int(time.time()):
            return None
        return AuthenticatedUser(
            email=payload["sub"],
            name=payload["name"],
            role=UserRole(payload["role"]),
        )
    except Exception:
        return None


def authenticate_user(email: str, password: str) -> Optional[AuthenticatedUser]:
    record = _DEMO_USERS.get(email.strip().lower())
    if not record:
        return None
    pw_hash = hashlib.sha256(password.encode("utf-8")).hexdigest()
    if not hmac.compare_digest(pw_hash, record["password_hash"]):
        return None
    return AuthenticatedUser(
        email=email.strip().lower(),
        name=record["name"],
        role=UserRole(record["role"]),
    )


def get_current_user(request: Request) -> AuthenticatedUser:
    settings: Settings = request.app.state.incident_service.repo.settings
    if not settings.auth_enabled:
        return AuthenticatedUser(
            email="admin@sentinelai.local",
            name="Local Admin",
            role=UserRole.ADMIN,
        )

    auth_header = request.headers.get("Authorization", "")
    if not auth_header.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid Authorization Bearer token.",
        )
    token = auth_header.removeprefix("Bearer ").strip()
    user = decode_access_token(token, settings.jwt_secret)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired access token.",
        )
    return user


def require_roles(*allowed_roles: UserRole):
    """FastAPI dependency enforcing RBAC roles."""

    def _checker(user: AuthenticatedUser = Depends(get_current_user)) -> AuthenticatedUser:
        if user.role not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{user.role.value}' is not authorized for this action.",
            )
        return user

    return _checker
