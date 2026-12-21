"""Pydantic schemas for authentication and user serialization."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, EmailStr, Field

from app.models.user import UserRole


class UserRegisterRequest(BaseModel):
    """Request body for `POST /api/v1/auth/register`."""

    email: EmailStr = Field(..., description="Unique email address for the account.")
    password: str = Field(
        ...,
        min_length=8,
        max_length=128,
        description="Account password (hashed with Argon2; never stored in plain text).",
    )


class UserLoginRequest(BaseModel):
    """Request body for `POST /api/v1/auth/login`."""

    email: EmailStr = Field(..., description="Registered email address.")
    password: str = Field(
        ...,
        min_length=1,
        max_length=128,
        description="Account password.",
    )


class UserResponse(BaseModel):
    """Public user representation (never exposes `hashed_password`)."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    email: str
    role: UserRole
    is_active: bool
    created_at: datetime


class TokenResponse(BaseModel):
    """JWT bearer token response returned on successful login."""

    access_token: str
    token_type: str = "bearer"
    expires_in: int = Field(gt=0, description="Token lifetime in seconds.")
