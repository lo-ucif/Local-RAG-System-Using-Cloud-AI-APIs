"""Structured models for multi-turn RAG conversations and chat history."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

MessageRole = Literal["user", "ai"]


class ConversationMessage(BaseModel):
    """Single message stored inside a conversation session."""

    role: MessageRole
    content: str = Field(min_length=1)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    metadata: dict[str, Any] = Field(default_factory=dict)


class ConversationSession(BaseModel):
    """Metadata snapshot describing an independent conversation session."""

    session_id: str = Field(min_length=1)
    owner_id: str | None = Field(default=None)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    message_count: int = Field(default=0, ge=0)
