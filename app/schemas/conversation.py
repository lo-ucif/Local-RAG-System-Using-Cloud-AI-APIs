"""Pydantic schemas for the Conversation & Session Management API."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from app.models.conversation import MessageRole


class ConversationCreateRequest(BaseModel):
    """Optional request body for `POST /api/v1/conversations`."""

    session_id: str | None = Field(
        default=None,
        description="Optional explicit session ID. Auto-generated if omitted.",
    )


class MessageSchema(BaseModel):
    """Serialized conversation message."""

    role: MessageRole
    content: str
    timestamp: datetime
    metadata: dict[str, Any] = Field(default_factory=dict)


class ConversationSummarySchema(BaseModel):
    """Summary metadata for a single conversation session."""

    session_id: str
    created_at: datetime
    updated_at: datetime
    message_count: int = Field(ge=0)


class ConversationListResponse(BaseModel):
    """Response body for `GET /api/v1/conversations`."""

    conversations: list[ConversationSummarySchema]
    total: int = Field(ge=0)


class ConversationDetailResponse(BaseModel):
    """Response body for `GET /api/v1/conversations/{session_id}`."""

    session_id: str
    created_at: datetime
    updated_at: datetime
    message_count: int = Field(ge=0)
    messages: list[MessageSchema]


class ConversationDeleteResponse(BaseModel):
    """Response body for `DELETE /api/v1/conversations/{session_id}`."""

    session_id: str
    message: str
