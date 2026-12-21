"""FastAPI dependency injection providers for shared backend services."""

from __future__ import annotations

from functools import lru_cache

from app.core.config import get_settings
from app.services.conversation_service import ConversationService
from app.services.document_service import DocumentService


@lru_cache(maxsize=1)
def get_conversation_service() -> ConversationService:
    """Return the shared `ConversationService` instance."""
    return ConversationService(settings=get_settings())


@lru_cache(maxsize=1)
def get_document_service() -> DocumentService:
    """Return the shared `DocumentService` instance."""
    return DocumentService(settings=get_settings())
