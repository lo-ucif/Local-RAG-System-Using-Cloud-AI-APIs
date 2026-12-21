"""Admin-only API endpoints requiring the `admin` role."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.dependencies import get_document_service, require_admin
from app.core.database import get_db
from app.models.user import User
from app.schemas.auth import UserResponse
from app.schemas.document import DocumentListResponse
from app.services.document_service import DocumentService

router = APIRouter(prefix="/admin", tags=["Admin"])


@router.get(
    "/users",
    response_model=list[UserResponse],
    status_code=status.HTTP_200_OK,
    summary="List all registered users (admin only)",
)
def list_all_users(
    _: Annotated[User, Depends(require_admin)],
    db: Annotated[Session, Depends(get_db)],
) -> list[UserResponse]:
    """Return public profiles for all registered users."""
    users = db.scalars(select(User).order_by(User.created_at.asc())).all()
    return [UserResponse.model_validate(user) for user in users]


@router.get(
    "/documents",
    response_model=DocumentListResponse,
    status_code=status.HTTP_200_OK,
    summary="List all indexed documents across users (admin only)",
)
def list_all_documents(
    _: Annotated[User, Depends(require_admin)],
    document_service: Annotated[DocumentService, Depends(get_document_service)],
) -> DocumentListResponse:
    """Return all documents indexed in ChromaDB across every user."""
    documents = document_service.list_documents(owner_id=None)
    return DocumentListResponse(documents=documents, total=len(documents))
