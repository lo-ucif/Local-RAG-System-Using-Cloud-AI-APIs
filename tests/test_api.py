"""Tests for Phase 10 — FastAPI REST API endpoints."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
from langchain_core.prompt_values import ChatPromptValue
from langchain_core.runnables import RunnableLambda

from app.api.dependencies import get_conversation_service, get_document_service
from app.core.config import Settings, get_settings
from app.core.database import get_db, get_session_factory, init_db
from app.main import create_app
from app.services.conversation_service import ConversationService
from app.services.document_service import DocumentService
from app.services.llm_client import InvalidAPIKeyError
from app.services.retriever import get_retriever
from app.services.vector_store import get_vector_store

FIXTURES_DIR = Path(__file__).parent / "fixtures"


class FakeEmbeddings(Embeddings):
    """Deterministic offline embeddings for FastAPI integration tests."""

    def _embed(self, text: str) -> list[float]:
        seed = hashlib.sha256(text.encode()).digest()
        return [seed[i % len(seed)] / 255.0 for i in range(32)]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class FakeRAGLLM:
    """Deterministic offline LLM runnable handling rewrite + grounded QA."""

    def as_runnable(self) -> RunnableLambda[ChatPromptValue, AIMessage]:
        def _respond(prompt_value: ChatPromptValue) -> AIMessage:
            messages = prompt_value.to_messages()
            system_text = str(messages[0].content).lower()
            latest = str(messages[-1].content)
            if "rewrite the latest question" in system_text:
                return AIMessage(content=f"Rewritten: {latest}")
            return AIMessage(content="Grounded answer from indexed documents [Source 1].")

        return RunnableLambda(_respond)


@pytest.fixture
def api_context(tmp_path: Path):
    """Create an isolated authenticated FastAPI TestClient wired to temp DB & ChromaDB."""
    db_url = f"sqlite:///{(tmp_path / 'test_api.db').resolve().as_posix()}"
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        APP_ENV="test",
        CHROMA_PERSIST_DIR=str(tmp_path / "chroma_db"),
        CHROMA_COLLECTION_NAME="rag_documents",
        DOCUMENTS_DIR=str(tmp_path / "documents"),
        MAX_UPLOAD_SIZE_MB=1,
        DATABASE_URL=db_url,
        SECRET_KEY="test-only-super-secret-jwt-key-not-for-production",
        JWT_ALGORITHM="HS256",
        ACCESS_TOKEN_EXPIRE_MINUTES=30,
    )
    init_db(db_url)
    session_factory = get_session_factory(db_url)

    def _override_get_db():
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    embeddings = FakeEmbeddings()
    store = get_vector_store(
        collection_name="rag_documents",
        persist_directory=tmp_path / "chroma_db",
        embedding_function=embeddings,
        settings=settings,
    )
    doc_service = DocumentService(
        settings=settings,
        documents_dir=tmp_path / "documents",
        vector_store=store,
    )
    conv_service = ConversationService(
        settings=settings,
        llm=FakeRAGLLM().as_runnable(),
        retriever=get_retriever(vector_store=store, top_k=3, settings=settings),
    )

    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_db] = _override_get_db
    app.dependency_overrides[get_document_service] = lambda: doc_service
    app.dependency_overrides[get_conversation_service] = lambda: conv_service

    with TestClient(app) as client:
        # Register and authenticate a test user so protected endpoints run with a real JWT.
        reg = client.post(
            "/api/v1/auth/register",
            json={"email": "api-user@example.com", "password": "StrongPassword123!"},
        )
        assert reg.status_code == 201
        login = client.post(
            "/api/v1/auth/login",
            json={"email": "api-user@example.com", "password": "StrongPassword123!"},
        )
        assert login.status_code == 200
        token = login.json()["access_token"]
        client.headers.update({"Authorization": f"Bearer {token}"})
        yield client, doc_service, conv_service, tmp_path

    app.dependency_overrides.clear()


def test_health_check_and_docs(api_context) -> None:
    client, *_ = api_context

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    assert client.get("/docs").status_code == 200
    assert client.get("/redoc").status_code == 200

    schema = client.get("/openapi.json")
    assert schema.status_code == 200
    paths = schema.json()["paths"]
    assert "/api/v1/chat/" in paths
    assert "/api/v1/documents/upload" in paths
    assert "/api/v1/documents" in paths
    assert "/api/v1/documents/{document_id}" in paths
    assert "/api/v1/conversations" in paths
    assert "/api/v1/conversations/{session_id}" in paths


def test_cors_allows_configured_react_origin(api_context) -> None:
    client, *_ = api_context
    res = client.options(
        "/api/v1/chat/",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert res.status_code == 200
    assert res.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_document_upload_list_dedup_and_delete(api_context) -> None:
    client, _, _, tmp_path = api_context

    # Initially empty
    empty_list = client.get("/api/v1/documents")
    assert empty_list.status_code == 200
    assert empty_list.json() == {"documents": [], "total": 0}

    # Upload real TXT fixture -> Loader -> Splitter -> Embeddings -> ChromaDB
    txt_bytes = (FIXTURES_DIR / "sample.txt").read_bytes()
    upload = client.post(
        "/api/v1/documents/upload",
        files={"file": ("sample.txt", txt_bytes, "text/plain")},
    )
    assert upload.status_code == 201
    doc_data = upload.json()["document"]
    doc_id = doc_data["document_id"]
    assert doc_data["filename"] == "sample.txt"
    assert doc_data["file_type"] == "txt"
    assert doc_data["chunk_count"] >= 1
    assert doc_data["chunks_added"] == doc_data["chunk_count"]
    assert doc_data["chunks_skipped"] == 0

    # Re-uploading identical file prevents duplicate chunks in ChromaDB
    dup_upload = client.post(
        "/api/v1/documents/upload",
        files={"file": ("sample.txt", txt_bytes, "text/plain")},
    )
    assert dup_upload.status_code == 201
    assert dup_upload.json()["document"]["chunks_added"] == 0
    assert dup_upload.json()["document"]["chunks_skipped"] == doc_data["chunk_count"]

    # Also upload real PDF fixture
    pdf_bytes = (FIXTURES_DIR / "sample.pdf").read_bytes()
    pdf_upload = client.post(
        "/api/v1/documents/upload",
        files={"file": ("sample.pdf", pdf_bytes, "application/pdf")},
    )
    assert pdf_upload.status_code == 201
    assert pdf_upload.json()["document"]["chunk_count"] == 2

    # List returns both indexed documents
    listed = client.get("/api/v1/documents")
    assert listed.status_code == 200
    assert listed.json()["total"] == 2
    assert {d["filename"] for d in listed.json()["documents"]} == {"sample.txt", "sample.pdf"}

    # Delete removes document from ChromaDB and disk
    deleted = client.delete(f"/api/v1/documents/{doc_id}")
    assert deleted.status_code == 200
    assert deleted.json()["deleted_chunks"] == doc_data["chunk_count"]
    assert list((tmp_path / "documents").glob(f"{doc_id}_*")) == []

    # Deleting again returns 404
    missing_delete = client.delete(f"/api/v1/documents/{doc_id}")
    assert missing_delete.status_code == 404


def test_document_upload_validation_errors(api_context) -> None:
    client, _, _, tmp_path = api_context

    # Unsupported extension
    bad_ext = client.post(
        "/api/v1/documents/upload",
        files={"file": ("data.csv", b"a,b\n1,2", "text/csv")},
    )
    assert bad_ext.status_code == 400
    assert bad_ext.json()["error"] == "UnsupportedFileTypeError"

    # Empty file
    empty_file = client.post(
        "/api/v1/documents/upload",
        files={"file": ("empty.txt", b"", "text/plain")},
    )
    assert empty_file.status_code == 400
    assert empty_file.json()["error"] == "EmptyDocumentError"

    # Whitespace-only file (must be rejected AND cleaned up from disk)
    blank_file = client.post(
        "/api/v1/documents/upload",
        files={"file": ("blank.txt", b"   \n\t  ", "text/plain")},
    )
    assert blank_file.status_code == 400
    assert blank_file.json()["error"] == "EmptyDocumentError"
    assert not (tmp_path / "documents").exists() or list((tmp_path / "documents").glob("*blank*")) == []

    # Oversized file (> 1 MB configured in fixture)
    oversized = client.post(
        "/api/v1/documents/upload",
        files={"file": ("huge.txt", b"x" * (1024 * 1024 + 10), "text/plain")},
    )
    assert oversized.status_code == 413
    assert oversized.json()["error"] == "DocumentUploadTooLargeError"


def test_chat_and_conversation_lifecycle(api_context) -> None:
    client, *_ = api_context

    # Seed one document via upload endpoint so RAG retrieves real ChromaDB chunks
    txt_bytes = (FIXTURES_DIR / "sample.txt").read_bytes()
    upload = client.post(
        "/api/v1/documents/upload",
        files={"file": ("sample.txt", txt_bytes, "text/plain")},
    )
    assert upload.status_code == 201

    # Explicitly create a conversation session
    created = client.post("/api/v1/conversations", json={"session_id": "sess-1"})
    assert created.status_code == 201
    assert created.json()["session_id"] == "sess-1"
    assert created.json()["message_count"] == 0

    # Duplicate session ID returns 409
    assert client.post("/api/v1/conversations", json={"session_id": "sess-1"}).status_code == 409

    # First chat turn
    turn1 = client.post(
        "/api/v1/chat/",
        json={"session_id": "sess-1", "question": "What is RAG?"},
    )
    assert turn1.status_code == 200
    body1 = turn1.json()
    assert body1["session_id"] == "sess-1"
    assert body1["standalone_question"] == "What is RAG?"
    assert "Grounded answer" in body1["answer"]
    assert len(body1["sources"]) == 1
    assert body1["sources"][0]["filename"] == "sample.txt"

    # Second chat turn triggers contextual question rewriting
    turn2 = client.post(
        "/api/v1/chat/",
        json={"session_id": "sess-1", "question": "Tell me more about it"},
    )
    assert turn2.status_code == 200
    assert turn2.json()["standalone_question"].startswith("Rewritten:")

    # List conversations
    conv_list = client.get("/api/v1/conversations")
    assert conv_list.status_code == 200
    assert conv_list.json()["total"] == 1
    assert conv_list.json()["conversations"][0]["message_count"] == 4

    # Get conversation detail with full message history
    detail = client.get("/api/v1/conversations/sess-1")
    assert detail.status_code == 200
    assert len(detail.json()["messages"]) == 4
    assert [m["role"] for m in detail.json()["messages"]] == ["user", "ai", "user", "ai"]

    # Delete conversation
    deleted = client.delete("/api/v1/conversations/sess-1")
    assert deleted.status_code == 200
    assert client.get("/api/v1/conversations/sess-1").status_code == 404
    assert client.delete("/api/v1/conversations/sess-1").status_code == 404


def test_chat_auto_creates_session_and_validates_errors(api_context) -> None:
    client, _, conv_service, _ = api_context

    # Omitting session_id creates one automatically
    res = client.post("/api/v1/chat/", json={"question": "Hello?"})
    assert res.status_code == 200
    assert res.json()["session_id"]

    # Whitespace-only question returns 400
    blank_q = client.post("/api/v1/chat/", json={"question": "   "})
    assert blank_q.status_code == 400
    assert blank_q.json()["error"] == "InvalidQueryError"

    # Empty string fails Pydantic validation with 422
    empty_q = client.post("/api/v1/chat/", json={"question": ""})
    assert empty_q.status_code == 422

    # Simulated upstream LLM auth failure returns 502 without leaking secrets
    failing_llm = RunnableLambda(
        lambda _: (_ for _ in ()).throw(InvalidAPIKeyError("Invalid API key."))
    )
    conv_service._llm = failing_llm
    auth_fail = client.post("/api/v1/chat/", json={"question": "Trigger error"})
    assert auth_fail.status_code == 502
    assert auth_fail.json()["error"] == "InvalidAPIKeyError"
