"""Password hashing (Argon2 via pwdlib) and JWT token helpers (PyJWT)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import jwt
from pwdlib import PasswordHash
from pwdlib.exceptions import UnknownHashError

from app.core.config import Settings, get_settings

_password_hasher = PasswordHash.recommended()


class SecurityError(Exception):
    """Base exception for authentication and cryptographic failures."""


class MissingSecretKeyError(SecurityError):
    """Raised when SECRET_KEY is not configured in the environment."""


class InvalidTokenError(SecurityError):
    """Raised when a JWT is missing, malformed, expired, or fails verification."""


def hash_password(plain_password: str) -> str:
    """Hash a plain-text password using Argon2id."""
    return _password_hasher.hash(plain_password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify a plain-text password against an Argon2 hash."""
    try:
        return _password_hasher.verify(plain_password, hashed_password)
    except (UnknownHashError, ValueError, TypeError):
        return False


MIN_SECRET_KEY_LENGTH = 32


def _require_secret_key(settings: Settings) -> str:
    secret = settings.get_secret_key()
    if not secret:
        raise MissingSecretKeyError(
            "Missing SECRET_KEY. Configure a strong SECRET_KEY in your local .env file."
        )
    if len(secret) < MIN_SECRET_KEY_LENGTH:
        raise MissingSecretKeyError(
            f"SECRET_KEY is too short (minimum {MIN_SECRET_KEY_LENGTH} characters required)."
        )
    return secret


def create_access_token(
    subject: str,
    *,
    role: str,
    settings: Settings | None = None,
    expires_delta: timedelta | None = None,
) -> str:
    """Generate a signed JWT access token with explicit algorithm and expiration."""
    cfg = settings or get_settings()
    secret = _require_secret_key(cfg)

    now = datetime.now(UTC)
    expire = now + (
        expires_delta
        if expires_delta is not None
        else timedelta(minutes=cfg.access_token_expire_minutes)
    )
    payload: dict[str, Any] = {
        "sub": subject,
        "role": role,
        "iat": int(now.timestamp()),
        "exp": int(expire.timestamp()),
    }
    return jwt.encode(payload, secret, algorithm=cfg.jwt_algorithm)


def decode_access_token(
    token: str,
    *,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Validate and decode a JWT access token using the configured algorithm."""
    cfg = settings or get_settings()
    secret = _require_secret_key(cfg)

    try:
        payload = jwt.decode(
            token,
            secret,
            algorithms=[cfg.jwt_algorithm],
            options={"require": ["sub", "exp"]},
        )
    except jwt.ExpiredSignatureError as exc:
        raise InvalidTokenError("Access token has expired.") from exc
    except jwt.PyJWTError as exc:
        raise InvalidTokenError("Invalid authentication token.") from exc

    subject = payload.get("sub")
    if not isinstance(subject, str) or not subject.strip():
        raise InvalidTokenError("Invalid authentication token subject.")

    return payload
