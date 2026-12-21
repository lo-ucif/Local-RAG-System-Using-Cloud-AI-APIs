"""FastAPI dependency injection providers for services and authentication."""

from __future__ import annotations

from functools import lru_cache
from typing import Annotated

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.database import get_db, get_session_factory
from app.core.security import InvalidTokenError, decode_access_token
from app.memory.chat_history import PostgresChatHistoryStore
from app.models.user import User
from app.services.conversation_service import ConversationService
from app.services.document_service import DocumentService

oauth2_scheme = OAuth2PasswordBearer(
    tokenUrl="/api/v1/auth/login",
    scheme_name="BearerAuth",
    auto_error=False,
)


@lru_cache(maxsize=1)
def get_conversation_service() -> ConversationService:
    """Return the shared `ConversationService` backed by PostgreSQL/SQLite history."""
    settings = get_settings()
    history_store = PostgresChatHistoryStore(
        session_factory=get_session_factory(),
        max_messages=settings.chat_history_limit,
    )
    return ConversationService(history_store=history_store, settings=settings)


@lru_cache(maxsize=1)
def get_document_service() -> DocumentService:
    """Return the shared `DocumentService` backed by PostgreSQL/SQLite metadata."""
    settings = get_settings()
    return DocumentService(
        settings=settings,
        session_factory=get_session_factory(),
    )


def get_current_user(
    token: Annotated[str | None, Depends(oauth2_scheme)],
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> User:
    """Validate the Bearer JWT and return the active authenticated `User`."""
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication credentials were not provided.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        payload = decode_access_token(token, settings=settings)
    except InvalidTokenError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    user_id = str(payload["sub"])
    user = db.get(User, user_id)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authenticated user no longer exists.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User account is inactive.",
        )

    return user


def require_admin(
    current_user: Annotated[User, Depends(get_current_user)],
) -> User:
    """Require the authenticated user to hold the `admin` role."""
    if current_user.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Administrator privileges are required.",
        )
    return current_user
