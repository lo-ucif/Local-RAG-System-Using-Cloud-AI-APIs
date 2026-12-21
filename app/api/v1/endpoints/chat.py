"""Chat API endpoint for authenticated conversational RAG question answering."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, status

from app.api.dependencies import get_conversation_service, get_current_user
from app.models.user import User
from app.schemas.chat import ChatRequest, ChatResponse, SourceResponse
from app.services.conversation_service import ConversationService
from app.services.retriever import InvalidQueryError

router = APIRouter(prefix="/chat", tags=["Chat"])


@router.post(
    "/",
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
    summary="Ask a question using conversational RAG",
)
def chat(
    payload: ChatRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    conversation_service: Annotated[ConversationService, Depends(get_conversation_service)],
) -> ChatResponse:
    """Run a grounded, user-isolated multi-turn RAG turn."""
    question = payload.question.strip()
    if not question:
        raise InvalidQueryError("Question must not be empty or whitespace-only.")

    if payload.session_id is None:
        session_id = conversation_service.create_session(owner_id=current_user.id).session_id
    else:
        requested_id = payload.session_id.strip()
        if not requested_id:
            session_id = conversation_service.create_session(owner_id=current_user.id).session_id
        elif not conversation_service.history_store.session_exists(requested_id):
            session_id = conversation_service.create_session(
                requested_id,
                owner_id=current_user.id,
            ).session_id
        else:
            session_id = requested_id

    # ConversationService verifies session ownership and filters retrieval by owner_id.
    result = conversation_service.ask(
        session_id=session_id,
        question=question,
        owner_id=current_user.id,
        top_k=payload.top_k,
    )

    return ChatResponse(
        session_id=result.session_id,
        question=result.question,
        standalone_question=result.standalone_question,
        answer=result.answer,
        sources=[
            SourceResponse(
                filename=src.filename,
                source=src.source,
                file_path=src.file_path,
                file_type=src.file_type,
                page=src.page,
                chunk_index=src.chunk_index,
                metadata=src.metadata,
            )
            for src in result.sources
        ],
    )
