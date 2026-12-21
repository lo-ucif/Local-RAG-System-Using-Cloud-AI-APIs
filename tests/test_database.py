"""Tests for SQLAlchemy database configuration, models, and /health/db."""

from __future__ import annotations

import hashlib
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings

from app.core.config import Settings, get_settings
from app.core.database import (
    check_db_connection,
    get_session_factory,
    init_db,
    list_existing_tables,
    normalize_database_url,
)
from app.core.security import hash_password
from app.main import create_app
from app.memory.chat_history import PostgresChatHistoryStore
from app.models.document_record import DocumentRecordModel
from app.models.user import User
from app.services.document_service import DocumentService
from app.services.vector_store import get_vector_store


class FakeEmbeddings(Embeddings):
    def _embed(self, text: str) -> list[float]:
        seed = hashlib.sha256(text.encode()).digest()
        return [seed[i % len(seed)] / 255.0 for i in range(16)]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def test_normalize_database_url_uses_psycopg_v3() -> None:
    assert normalize_database_url("postgresql://u:p@h/db?sslmode=require") == (
        "postgresql+psycopg://u:p@h/db?sslmode=require"
    )
    assert normalize_database_url("postgres://u:p@h/db") == "postgresql+psycopg://u:p@h/db"
    assert normalize_database_url("postgresql+psycopg://u:p@h/db") == (
        "postgresql+psycopg://u:p@h/db"
    )
    assert normalize_database_url("sqlite:///./local.db") == "sqlite:///./local.db"


def test_health_db_endpoint_connected_and_error(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'health.db').resolve().as_posix()}"
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        DATABASE_URL=db_url,
    )
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings

    with TestClient(app) as client:
        ok = client.get("/health/db")
        assert ok.status_code == 200
        assert ok.json()["status"] == "connected"
        assert ok.json()["database"] == "sqlite"

        with patch(
            "app.main.check_db_connection",
            side_effect=RuntimeError("Database connectivity check failed."),
        ):
            fail = client.get("/health/db")
            assert fail.status_code == 503
            assert fail.json()["error"] == "DatabaseUnavailable"

    app.dependency_overrides.clear()


def test_relational_models_user_conversations_messages_and_documents(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'relational.db').resolve().as_posix()}"
    init_db(db_url)
    tables = list_existing_tables(db_url)
    assert {"users", "documents", "conversations", "messages"}.issubset(set(tables))

    assert check_db_connection(db_url)["status"] == "connected"
    session_factory = get_session_factory(db_url)

    # Create and retrieve a user
    with session_factory() as db:
        user = User(
            email="dbuser@example.com",
            hashed_password=hash_password("StrongPassword123!"),
            role="user",
            is_active=True,
        )
        db.add(user)
        db.commit()
        user_id = user.id

    with session_factory() as db:
        fetched = db.get(User, user_id)
        assert fetched is not None
        assert fetched.email == "dbuser@example.com"

    # Persist conversation & messages via PostgresChatHistoryStore
    chat_store = PostgresChatHistoryStore(session_factory=session_factory, max_messages=10)
    chat_store.create_session("conv-db-1", owner_id=user_id)
    chat_store.add_message("conv-db-1", "user", "Hello DB")
    chat_store.add_message("conv-db-1", "ai", "Hi from DB", metadata={"source_filenames": ["a.txt"]})

    sessions = chat_store.list_sessions(owner_id=user_id)
    assert len(sessions) == 1
    assert sessions[0].message_count == 2

    # Persist document metadata in SQL DB while vectors stay in ChromaDB
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        CHROMA_PERSIST_DIR=str(tmp_path / "chroma_db"),
        DOCUMENTS_DIR=str(tmp_path / "docs"),
    )
    chroma_store = get_vector_store(
        persist_directory=tmp_path / "chroma_db",
        embedding_function=FakeEmbeddings(),
        settings=settings,
    )
    doc_service = DocumentService(
        settings=settings,
        documents_dir=tmp_path / "docs",
        vector_store=chroma_store,
        session_factory=session_factory,
    )

    uploaded = doc_service.ingest_upload(
        "guide.txt",
        b"Neon PostgreSQL stores metadata and chat history; ChromaDB stores vectors.",
        owner_id=user_id,
    )
    listed = doc_service.list_documents(owner_id=user_id)
    assert len(listed) == 1
    assert listed[0].document_id == uploaded.document_id

    with session_factory() as db:
        db_row = db.get(DocumentRecordModel, uploaded.document_id)
        assert db_row is not None
        assert db_row.owner_id == user_id
        assert db_row.filename == "guide.txt"

    # Delete removes both ChromaDB chunks AND SQL metadata row
    deleted_chunks = doc_service.delete_document(uploaded.document_id, owner_id=user_id)
    assert deleted_chunks == 1
    assert doc_service.list_documents(owner_id=user_id) == []
