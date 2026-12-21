"""Session-isolated chat history storage with a PostgreSQL-ready interface.

Uses an abstract `BaseChatHistoryStore` so the application runs today with the
thread-safe `InMemoryChatHistoryStore` and can switch to PostgreSQL later
without changing `ConversationService` or any RAG pipeline logic.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from datetime import UTC, datetime
from threading import RLock
from typing import Any
from uuid import uuid4

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from sqlalchemy import delete, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from app.models.conversation import (
    ConversationMessage,
    ConversationSession,
    MessageRole,
)
from app.models.conversation_db import ConversationModel, MessageModel

DEFAULT_MAX_MESSAGES = 10


class ChatHistoryError(Exception):
    """Base exception for chat history and session storage failures."""


class InvalidSessionIdError(ChatHistoryError):
    """Raised when a session ID is missing, empty, or not a string."""


class SessionNotFoundError(ChatHistoryError):
    """Raised when attempting to access a session that does not exist."""


class SessionAlreadyExistsError(ChatHistoryError):
    """Raised when creating a session with an ID that already exists."""


class InvalidHistoryConfigError(ChatHistoryError):
    """Raised when message history configuration limits are invalid."""


def validate_session_id(session_id: object) -> str:
    """Validate and normalize a session identifier."""
    if not isinstance(session_id, str):
        raise InvalidSessionIdError(
            f"session_id must be a string, got {type(session_id).__name__}."
        )
    cleaned = session_id.strip()
    if not cleaned:
        raise InvalidSessionIdError("session_id must not be empty or whitespace-only.")
    return cleaned


def validate_message_limit(limit: object) -> int:
    """Validate a positive integer message history limit."""
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise InvalidHistoryConfigError(
            f"max_messages must be an integer, got {type(limit).__name__}."
        )
    if limit <= 0:
        raise InvalidHistoryConfigError(f"max_messages must be > 0, got {limit}.")
    return limit


def to_langchain_messages(messages: Sequence[ConversationMessage]) -> list[BaseMessage]:
    """Convert stored `ConversationMessage` items into LangChain `BaseMessage` objects."""
    converted: list[BaseMessage] = []
    for msg in messages:
        if msg.role == "user":
            converted.append(HumanMessage(content=msg.content))
        else:
            converted.append(AIMessage(content=msg.content))
    return converted


class BaseChatHistoryStore(ABC):
    """Abstract storage contract for session-isolated chat history backends."""

    @abstractmethod
    def create_session(
        self,
        session_id: str | None = None,
        *,
        owner_id: str | None = None,
    ) -> ConversationSession:
        """Create and return a new isolated conversation session."""

    @abstractmethod
    def session_exists(self, session_id: str) -> bool:
        """Return whether a session exists."""

    @abstractmethod
    def get_session(self, session_id: str) -> ConversationSession:
        """Return metadata for an existing session."""

    @abstractmethod
    def list_sessions(self, *, owner_id: str | None = None) -> list[ConversationSession]:
        """Return metadata snapshots for known sessions (optionally filtered by owner)."""

    @abstractmethod
    def add_message(
        self,
        session_id: str,
        role: MessageRole,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> ConversationMessage:
        """Append a message to an existing session, honoring history limits."""

    @abstractmethod
    def get_messages(
        self,
        session_id: str,
        *,
        limit: int | None = None,
    ) -> list[ConversationMessage]:
        """Return stored messages for a session (optionally capped to the latest `limit`)."""

    @abstractmethod
    def clear_messages(self, session_id: str) -> None:
        """Remove all messages from an existing session while keeping the session."""

    @abstractmethod
    def delete_session(self, session_id: str) -> None:
        """Delete an existing session and all of its stored messages."""


class _SessionRecord:
    __slots__ = ("created_at", "messages", "owner_id", "session_id", "updated_at")

    def __init__(self, session_id: str, owner_id: str | None = None) -> None:
        now = datetime.now(UTC)
        self.session_id = session_id
        self.owner_id = owner_id
        self.created_at = now
        self.updated_at = now
        self.messages: list[ConversationMessage] = []

    def to_model(self) -> ConversationSession:
        return ConversationSession(
            session_id=self.session_id,
            owner_id=self.owner_id,
            created_at=self.created_at,
            updated_at=self.updated_at,
            message_count=len(self.messages),
        )


class InMemoryChatHistoryStore(BaseChatHistoryStore):
    """Thread-safe in-memory implementation of `BaseChatHistoryStore`."""

    def __init__(self, max_messages: int = DEFAULT_MAX_MESSAGES) -> None:
        self.max_messages = validate_message_limit(max_messages)
        self._sessions: dict[str, _SessionRecord] = {}
        self._lock = RLock()

    def _require_session(self, session_id: str) -> _SessionRecord:
        cleaned_id = validate_session_id(session_id)
        record = self._sessions.get(cleaned_id)
        if record is None:
            raise SessionNotFoundError(f"Conversation session '{cleaned_id}' was not found.")
        return record

    def create_session(
        self,
        session_id: str | None = None,
        *,
        owner_id: str | None = None,
    ) -> ConversationSession:
        with self._lock:
            resolved_id = uuid4().hex if session_id is None else validate_session_id(session_id)
            if resolved_id in self._sessions:
                raise SessionAlreadyExistsError(
                    f"Conversation session '{resolved_id}' already exists."
                )
            record = _SessionRecord(resolved_id, owner_id=owner_id)
            self._sessions[resolved_id] = record
            return record.to_model()

    def session_exists(self, session_id: str) -> bool:
        cleaned_id = validate_session_id(session_id)
        with self._lock:
            return cleaned_id in self._sessions

    def get_session(self, session_id: str) -> ConversationSession:
        with self._lock:
            return self._require_session(session_id).to_model()

    def list_sessions(self, *, owner_id: str | None = None) -> list[ConversationSession]:
        with self._lock:
            records = self._sessions.values()
            if owner_id is not None:
                records = [r for r in records if r.owner_id == owner_id]
            return [record.to_model() for record in records]

    def add_message(
        self,
        session_id: str,
        role: MessageRole,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> ConversationMessage:
        if not isinstance(content, str) or not content.strip():
            raise ChatHistoryError("Message content must be a non-empty string.")

        message = ConversationMessage(
            role=role,
            content=content.strip(),
            metadata=dict(metadata) if metadata else {},
        )
        with self._lock:
            record = self._require_session(session_id)
            record.messages.append(message)
            if len(record.messages) > self.max_messages:
                record.messages = record.messages[-self.max_messages :]
            record.updated_at = message.timestamp
            return message.model_copy(deep=True)

    def get_messages(
        self,
        session_id: str,
        *,
        limit: int | None = None,
    ) -> list[ConversationMessage]:
        resolved_limit = None if limit is None else validate_message_limit(limit)
        with self._lock:
            record = self._require_session(session_id)
            selected = (
                record.messages[-resolved_limit:]
                if resolved_limit is not None
                else record.messages
            )
            return [msg.model_copy(deep=True) for msg in selected]

    def clear_messages(self, session_id: str) -> None:
        with self._lock:
            record = self._require_session(session_id)
            record.messages.clear()
            record.updated_at = datetime.now(UTC)

    def delete_session(self, session_id: str) -> None:
        with self._lock:
            record = self._require_session(session_id)
            del self._sessions[record.session_id]


class PostgresChatHistoryStore(BaseChatHistoryStore):
    """SQLAlchemy-backed persistent chat history store (Neon PostgreSQL / SQLite).

    Persists conversations and messages in relational tables (`conversations`,
    `messages`) while keeping ChromaDB strictly responsible for vector storage.
    """

    def __init__(
        self,
        session_factory: sessionmaker[Session] | None = None,
        *,
        database_url: str | None = None,
        max_messages: int = DEFAULT_MAX_MESSAGES,
    ) -> None:
        self.max_messages = validate_message_limit(max_messages)
        if session_factory is not None:
            self._session_factory = session_factory
        else:
            from app.core.database import get_session_factory

            self._session_factory = get_session_factory(database_url)

    def _to_session_model(self, db: Session, record: ConversationModel) -> ConversationSession:
        count = int(
            db.scalar(
                select(func.count(MessageModel.id)).where(
                    MessageModel.session_id == record.session_id
                )
            )
            or 0
        )
        return ConversationSession(
            session_id=record.session_id,
            owner_id=record.owner_id,
            created_at=record.created_at,
            updated_at=record.updated_at,
            message_count=count,
        )

    def _require_record(self, db: Session, session_id: str) -> ConversationModel:
        cleaned_id = validate_session_id(session_id)
        record = db.get(ConversationModel, cleaned_id)
        if record is None:
            raise SessionNotFoundError(f"Conversation session '{cleaned_id}' was not found.")
        return record

    def create_session(
        self,
        session_id: str | None = None,
        *,
        owner_id: str | None = None,
    ) -> ConversationSession:
        resolved_id = uuid4().hex if session_id is None else validate_session_id(session_id)
        now = datetime.now(UTC)
        record = ConversationModel(
            session_id=resolved_id,
            owner_id=owner_id,
            created_at=now,
            updated_at=now,
        )
        with self._session_factory() as db:
            db.add(record)
            try:
                db.commit()
            except IntegrityError as exc:
                db.rollback()
                raise SessionAlreadyExistsError(
                    f"Conversation session '{resolved_id}' already exists."
                ) from exc
            db.refresh(record)
            return self._to_session_model(db, record)

    def session_exists(self, session_id: str) -> bool:
        cleaned_id = validate_session_id(session_id)
        with self._session_factory() as db:
            return db.get(ConversationModel, cleaned_id) is not None

    def get_session(self, session_id: str) -> ConversationSession:
        with self._session_factory() as db:
            record = self._require_record(db, session_id)
            return self._to_session_model(db, record)

    def list_sessions(self, *, owner_id: str | None = None) -> list[ConversationSession]:
        stmt = select(ConversationModel).order_by(ConversationModel.updated_at.desc())
        if owner_id is not None:
            stmt = stmt.where(ConversationModel.owner_id == owner_id)
        with self._session_factory() as db:
            records = db.scalars(stmt).all()
            return [self._to_session_model(db, record) for record in records]

    def add_message(
        self,
        session_id: str,
        role: MessageRole,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> ConversationMessage:
        if not isinstance(content, str) or not content.strip():
            raise ChatHistoryError("Message content must be a non-empty string.")

        now = datetime.now(UTC)
        cleaned_content = content.strip()
        meta_copy = dict(metadata) if metadata else {}

        with self._session_factory() as db:
            record = self._require_record(db, session_id)
            db_msg = MessageModel(
                session_id=record.session_id,
                role=role,
                content=cleaned_content,
                metadata_json=meta_copy,
                timestamp=now,
            )
            db.add(db_msg)
            record.updated_at = now
            db.flush()

            excess_ids = db.scalars(
                select(MessageModel.id)
                .where(MessageModel.session_id == record.session_id)
                .order_by(MessageModel.id.desc())
                .offset(self.max_messages)
            ).all()
            if excess_ids:
                db.execute(delete(MessageModel).where(MessageModel.id.in_(excess_ids)))

            db.commit()
            db.refresh(db_msg)
            return ConversationMessage(
                role=role,
                content=db_msg.content,
                timestamp=db_msg.timestamp,
                metadata=dict(db_msg.metadata_json or {}),
            )

    def get_messages(
        self,
        session_id: str,
        *,
        limit: int | None = None,
    ) -> list[ConversationMessage]:
        resolved_limit = None if limit is None else validate_message_limit(limit)
        with self._session_factory() as db:
            record = self._require_record(db, session_id)
            stmt = (
                select(MessageModel)
                .where(MessageModel.session_id == record.session_id)
                .order_by(MessageModel.id.desc())
            )
            if resolved_limit is not None:
                stmt = stmt.limit(resolved_limit)
            rows = list(reversed(db.scalars(stmt).all()))
            return [
                ConversationMessage(
                    role="user" if row.role == "user" else "ai",
                    content=row.content,
                    timestamp=row.timestamp,
                    metadata=dict(row.metadata_json or {}),
                )
                for row in rows
            ]

    def clear_messages(self, session_id: str) -> None:
        with self._session_factory() as db:
            record = self._require_record(db, session_id)
            db.execute(delete(MessageModel).where(MessageModel.session_id == record.session_id))
            record.updated_at = datetime.now(UTC)
            db.commit()

    def delete_session(self, session_id: str) -> None:
        with self._session_factory() as db:
            record = self._require_record(db, session_id)
            db.delete(record)
            db.commit()
