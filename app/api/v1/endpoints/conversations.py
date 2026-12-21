"""Authenticated conversation session management API endpoints."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Body, Depends, status

from app.api.dependencies import get_conversation_service, get_current_user
from app.models.user import User
from app.schemas.conversation import (
    ConversationCreateRequest,
    ConversationDeleteResponse,
    ConversationDetailResponse,
    ConversationListResponse,
    ConversationSummarySchema,
    MessageSchema,
)
from app.services.conversation_service import ConversationService

router = APIRouter(prefix="/conversations", tags=["Conversations"])


@router.post(
    "",
    response_model=ConversationSummarySchema,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new conversation session",
)
def create_conversation(
    current_user: Annotated[User, Depends(get_current_user)],
    conversation_service: Annotated[ConversationService, Depends(get_conversation_service)],
    payload: Annotated[ConversationCreateRequest | None, Body()] = None,
) -> ConversationSummarySchema:
    """Create and return a new isolated session owned by the authenticated user."""
    requested_id = payload.session_id if payload is not None else None
    session = conversation_service.create_session(requested_id, owner_id=current_user.id)
    return ConversationSummarySchema(
        session_id=session.session_id,
        created_at=session.created_at,
        updated_at=session.updated_at,
        message_count=session.message_count,
    )


@router.get(
    "",
    response_model=ConversationListResponse,
    status_code=status.HTTP_200_OK,
    summary="List the authenticated user's conversation sessions",
)
def list_conversations(
    current_user: Annotated[User, Depends(get_current_user)],
    conversation_service: Annotated[ConversationService, Depends(get_conversation_service)],
) -> ConversationListResponse:
    """List metadata for sessions owned by the authenticated user."""
    sessions = conversation_service.list_sessions(owner_id=current_user.id)
    summaries = [
        ConversationSummarySchema(
            session_id=s.session_id,
            created_at=s.created_at,
            updated_at=s.updated_at,
            message_count=s.message_count,
        )
        for s in sessions
    ]
    return ConversationListResponse(conversations=summaries, total=len(summaries))


@router.get(
    "/{session_id}",
    response_model=ConversationDetailResponse,
    status_code=status.HTTP_200_OK,
    summary="Get an owned conversation session and its message history",
)
def get_conversation(
    session_id: str,
    current_user: Annotated[User, Depends(get_current_user)],
    conversation_service: Annotated[ConversationService, Depends(get_conversation_service)],
) -> ConversationDetailResponse:
    """Retrieve metadata and full history for a session owned by the caller."""
    session = conversation_service.get_session(session_id, owner_id=current_user.id)
    messages = conversation_service.get_history(session.session_id, owner_id=current_user.id)
    return ConversationDetailResponse(
        session_id=session.session_id,
        created_at=session.created_at,
        updated_at=session.updated_at,
        message_count=session.message_count,
        messages=[
            MessageSchema(
                role=msg.role,
                content=msg.content,
                timestamp=msg.timestamp,
                metadata=msg.metadata,
            )
            for msg in messages
        ],
    )


@router.delete(
    "/{session_id}",
    response_model=ConversationDeleteResponse,
    status_code=status.HTTP_200_OK,
    summary="Delete an owned conversation session and its history",
)
def delete_conversation(
    session_id: str,
    current_user: Annotated[User, Depends(get_current_user)],
    conversation_service: Annotated[ConversationService, Depends(get_conversation_service)],
) -> ConversationDeleteResponse:
    """Delete a conversation session owned by the caller."""
    conversation_service.delete_session(session_id, owner_id=current_user.id)
    return ConversationDeleteResponse(
        session_id=session_id,
        message=f"Conversation session '{session_id}' deleted.",
    )
