"""Pydantic schemas for the Chat API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """Request body for `POST /api/v1/chat/`."""

    session_id: str | None = Field(
        default=None,
        description="Conversation session ID. A new session is created if omitted or unknown.",
    )
    question: str = Field(
        ...,
        min_length=1,
        description="Natural-language user question.",
    )
    top_k: int | None = Field(
        default=None,
        gt=0,
        le=20,
        description="Optional override for the number of retrieved document chunks.",
    )


class SourceResponse(BaseModel):
    """Source citation metadata returned alongside a generated answer."""

    filename: str | None = None
    source: str | None = None
    file_path: str | None = None
    file_type: str | None = None
    page: int | None = None
    chunk_index: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChatResponse(BaseModel):
    """Response body for `POST /api/v1/chat/`."""

    session_id: str
    question: str
    standalone_question: str
    answer: str
    sources: list[SourceResponse] = Field(default_factory=list)
