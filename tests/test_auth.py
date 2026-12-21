"""Tests for Phase 11 — Authentication, Authorization, and Multi-User Isolation."""

from __future__ import annotations

import math
import re
from datetime import timedelta
from pathlib import Path

import jwt
import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
from langchain_core.prompt_values import ChatPromptValue
from langchain_core.runnables import RunnableLambda

from app.api.dependencies import get_conversation_service, get_document_service
from app.core.config import Settings, get_settings
from app.core.database import get_db, get_session_factory, init_db
from app.core.security import create_access_token
from app.main import create_app
from app.models.user import User
from app.services.conversation_service import ConversationService
from app.services.document_service import DocumentService
from app.services.vector_store import get_vector_store

TEST_SECRET = "test-only-phase11-secret-key-do-not-use-in-production"
VOCAB = ("alpha", "beta", "secret", "project", "budget", "roadmap")


class SemanticFakeEmbeddings(Embeddings):
    """Deterministic L2-normalized embeddings so ChromaDB filters run end-to-end."""

    def _embed(self, text: str) -> list[float]:
        tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
        vec = [1.0 if word in tokens else 0.0 for word in VOCAB]
        norm = math.sqrt(sum(x * x for x in vec))
        if norm == 0.0:
            return [1.0 / math.sqrt(len(VOCAB))] * len(VOCAB)
        return [x / norm for x in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class EchoContextLLM:
    """Fake LLM that returns the retrieved context so isolation is directly asserted."""

    def as_runnable(self) -> RunnableLambda[ChatPromptValue, AIMessage]:
        def _respond(prompt_value: ChatPromptValue) -> AIMessage:
            messages = prompt_value.to_messages()
            system_text = str(messages[0].content).lower()
            human_text = str(messages[-1].content)
            if "rewrite the latest question" in system_text:
                return AIMessage(content=human_text)
            return AIMessage(content=f"CONTEXT_SEEN: {human_text}")

        return RunnableLambda(_respond)


@pytest.fixture
def auth_env(tmp_path: Path):
    """Spin up an isolated FastAPI app with temp SQLite DB and temp ChromaDB."""
    db_url = f"sqlite:///{(tmp_path / 'auth_test.db').resolve().as_posix()}"
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        APP_ENV="test",
        CHROMA_PERSIST_DIR=str(tmp_path / "chroma_db"),
        CHROMA_COLLECTION_NAME="rag_documents",
        DOCUMENTS_DIR=str(tmp_path / "documents"),
        DATABASE_URL=db_url,
        SECRET_KEY=TEST_SECRET,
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

    embeddings = SemanticFakeEmbeddings()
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
        llm=EchoContextLLM().as_runnable(),
        vector_store=store,
    )

    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_db] = _override_get_db
    app.dependency_overrides[get_document_service] = lambda: doc_service
    app.dependency_overrides[get_conversation_service] = lambda: conv_service

    with TestClient(app) as client:
        yield client, session_factory, settings, store

    app.dependency_overrides.clear()


def _register_and_login(
    client: TestClient,
    email: str,
    password: str = "StrongPassword123!",
) -> tuple[dict[str, object], dict[str, str]]:
    reg = client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password},
    )
    assert reg.status_code == 201
    login = client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": password},
    )
    assert login.status_code == 200
    token = login.json()["access_token"]
    return reg.json(), {"Authorization": f"Bearer {token}"}


def test_registration_duplicate_email_and_password_hashing(auth_env) -> None:
    client, session_factory, _, _ = auth_env

    res = client.post(
        "/api/v1/auth/register",
        json={"email": "Alice@Example.com", "password": "StrongPassword123!"},
    )
    assert res.status_code == 201
    data = res.json()
    assert data["email"] == "alice@example.com"
    assert data["role"] == "user"
    assert data["is_active"] is True
    assert "hashed_password" not in data
    assert "password" not in data

    # Verify stored password uses Argon2id hash (never plain text).
    with session_factory() as db:
        user = db.get(User, data["id"])
        assert user is not None
        assert user.hashed_password != "StrongPassword123!"
        assert user.hashed_password.startswith("$argon2")

    # Duplicate email (including different casing) returns 409 Conflict.
    dup = client.post(
        "/api/v1/auth/register",
        json={"email": "alice@example.com", "password": "AnotherPassword123!"},
    )
    assert dup.status_code == 409


def test_login_success_and_invalid_credentials(auth_env) -> None:
    client, *_ = auth_env
    _register_and_login(client, "bob@example.com", "CorrectHorse1!")

    ok = client.post(
        "/api/v1/auth/login",
        json={"email": "bob@example.com", "password": "CorrectHorse1!"},
    )
    assert ok.status_code == 200
    body = ok.json()
    assert body["token_type"] == "bearer"
    assert body["expires_in"] == 1800
    assert body["access_token"]

    bad_pw = client.post(
        "/api/v1/auth/login",
        json={"email": "bob@example.com", "password": "WrongPassword!"},
    )
    assert bad_pw.status_code == 401

    unknown = client.post(
        "/api/v1/auth/login",
        json={"email": "nobody@example.com", "password": "WrongPassword!"},
    )
    assert unknown.status_code == 401


def test_missing_invalid_and_expired_jwt_rejected(auth_env) -> None:
    client, _, settings, _ = auth_env
    user_data, _ = _register_and_login(client, "carol@example.com")

    # Missing JWT on protected endpoints returns 401
    for method, url in [
        ("GET", "/api/v1/auth/me"),
        ("GET", "/api/v1/documents"),
        ("GET", "/api/v1/conversations"),
        ("POST", "/api/v1/chat/"),
    ]:
        res = client.request(method, url, json={"question": "hi"} if method == "POST" else None)
        assert res.status_code == 401, f"Expected 401 for {method} {url}"

    # Malformed JWT returns 401
    bad = client.get("/api/v1/auth/me", headers={"Authorization": "Bearer not-a-jwt"})
    assert bad.status_code == 401

    # JWT signed with wrong secret returns 401
    wrong_secret_token = jwt.encode(
        {"sub": user_data["id"], "exp": 9999999999},
        "completely-different-secret-key-at-least-32-bytes",
        algorithm="HS256",
    )
    wrong = client.get(
        "/api/v1/auth/me",
        headers={"Authorization": f"Bearer {wrong_secret_token}"},
    )
    assert wrong.status_code == 401

    # Expired JWT returns 401
    expired = create_access_token(
        subject=str(user_data["id"]),
        role="user",
        settings=settings,
        expires_delta=timedelta(seconds=-10),
    )
    exp_res = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {expired}"})
    assert exp_res.status_code == 401


def test_inactive_user_and_admin_role_permissions(auth_env) -> None:
    client, session_factory, _, _ = auth_env
    regular_data, regular_headers = _register_and_login(client, "user@example.com")
    admin_data, admin_headers = _register_and_login(client, "admin@example.com")

    # Promote admin in DB directly (registration cannot self-assign admin).
    with session_factory() as db:
        admin_user = db.get(User, admin_data["id"])
        assert admin_user is not None
        admin_user.role = "admin"
        db.commit()

    # Regular user gets 403 on admin endpoints.
    assert client.get("/api/v1/admin/users", headers=regular_headers).status_code == 403
    assert client.get("/api/v1/admin/documents", headers=regular_headers).status_code == 403

    # Admin gets 200 and never sees hashed passwords.
    admin_users = client.get("/api/v1/admin/users", headers=admin_headers)
    assert admin_users.status_code == 200
    assert len(admin_users.json()) == 2
    assert all("hashed_password" not in u for u in admin_users.json())
    assert client.get("/api/v1/admin/documents", headers=admin_headers).status_code == 200

    # Deactivate regular user -> blocked with 403 on both /auth/me and /login.
    with session_factory() as db:
        reg_user = db.get(User, regular_data["id"])
        assert reg_user is not None
        reg_user.is_active = False
        db.commit()

    assert client.get("/api/v1/auth/me", headers=regular_headers).status_code == 403
    inactive_login = client.post(
        "/api/v1/auth/login",
        json={"email": "user@example.com", "password": "StrongPassword123!"},
    )
    assert inactive_login.status_code == 403


def test_cross_user_document_and_retrieval_isolation(auth_env) -> None:
    client, session_factory, _, store = auth_env
    alice, alice_headers = _register_and_login(client, "alice@docs.com")
    bob, bob_headers = _register_and_login(client, "bob@docs.com")
    admin, admin_headers = _register_and_login(client, "admin@docs.com")

    with session_factory() as db:
        u = db.get(User, admin["id"])
        assert u is not None
        u.role = "admin"
        db.commit()

    # Alice uploads her private document; Bob uploads his private document.
    alice_upload = client.post(
        "/api/v1/documents/upload",
        headers=alice_headers,
        files={"file": ("alpha.txt", b"Alpha secret project budget is 100 dollars.", "text/plain")},
    )
    bob_upload = client.post(
        "/api/v1/documents/upload",
        headers=bob_headers,
        files={"file": ("beta.txt", b"Beta secret project roadmap is Q4 launch.", "text/plain")},
    )
    assert alice_upload.status_code == 201
    assert bob_upload.status_code == 201
    alice_doc_id = alice_upload.json()["document"]["document_id"]
    bob_doc_id = bob_upload.json()["document"]["document_id"]

    # Verify owner_id is stored inside ChromaDB chunk metadata.
    stored = store.get(include=["metadatas"])
    owners = {m["owner_id"] for m in stored["metadatas"]}
    assert owners == {alice["id"], bob["id"]}

    # Listing is strictly scoped per user.
    alice_list = client.get("/api/v1/documents", headers=alice_headers).json()
    bob_list = client.get("/api/v1/documents", headers=bob_headers).json()
    admin_list = client.get("/api/v1/admin/documents", headers=admin_headers).json()

    assert [d["filename"] for d in alice_list["documents"]] == ["alpha.txt"]
    assert [d["filename"] for d in bob_list["documents"]] == ["beta.txt"]
    assert admin_list["total"] == 2

    # Bob CANNOT delete Alice's document.
    assert client.delete(f"/api/v1/documents/{alice_doc_id}", headers=bob_headers).status_code == 404
    # Alice's document is still intact.
    assert client.get("/api/v1/documents", headers=alice_headers).json()["total"] == 1

    # Retrieval via /api/v1/chat/ MUST apply owner_id filter in ChromaDB!
    bob_chat = client.post(
        "/api/v1/chat/",
        headers=bob_headers,
        json={"question": "What is the alpha secret project budget?"},
    )
    assert bob_chat.status_code == 200
    bob_body = bob_chat.json()
    assert "Alpha secret" not in bob_body["answer"]
    assert all(s["metadata"]["owner_id"] == bob["id"] for s in bob_body["sources"])

    alice_chat = client.post(
        "/api/v1/chat/",
        headers=alice_headers,
        json={"question": "What is the alpha secret project budget?"},
    )
    assert alice_chat.status_code == 200
    assert "Alpha secret" in alice_chat.json()["answer"]
    assert all(s["metadata"]["owner_id"] == alice["id"] for s in alice_chat.json()["sources"])

    # Bob can delete his own document.
    assert client.delete(f"/api/v1/documents/{bob_doc_id}", headers=bob_headers).status_code == 200
    assert client.get("/api/v1/documents", headers=bob_headers).json()["total"] == 0


def test_cross_user_conversation_isolation(auth_env) -> None:
    client, *_ = auth_env
    _, alice_headers = _register_and_login(client, "alice@chat.com")
    _, bob_headers = _register_and_login(client, "bob@chat.com")

    # Alice creates a session and chats in it.
    created = client.post(
        "/api/v1/conversations",
        headers=alice_headers,
        json={"session_id": "alice-private-session"},
    )
    assert created.status_code == 201

    msg = client.post(
        "/api/v1/chat/",
        headers=alice_headers,
        json={"session_id": "alice-private-session", "question": "Alice private question"},
    )
    assert msg.status_code == 200

    # Bob cannot see, read, delete, or post into Alice's session.
    assert client.get("/api/v1/conversations", headers=bob_headers).json()["total"] == 0
    assert (
        client.get("/api/v1/conversations/alice-private-session", headers=bob_headers).status_code
        == 404
    )
    assert (
        client.delete("/api/v1/conversations/alice-private-session", headers=bob_headers).status_code
        == 404
    )
    assert (
        client.post(
            "/api/v1/chat/",
            headers=bob_headers,
            json={"session_id": "alice-private-session", "question": "Hijack attempt"},
        ).status_code
        == 404
    )

    # Alice's history remains completely intact (2 messages: user + ai).
    alice_detail = client.get("/api/v1/conversations/alice-private-session", headers=alice_headers)
    assert alice_detail.status_code == 200
    assert len(alice_detail.json()["messages"]) == 2


def test_openapi_exposes_bearer_auth_scheme(auth_env) -> None:
    client, *_ = auth_env
    schema = client.get("/openapi.json").json()
    schemes = schema["components"]["securitySchemes"]
    assert "BearerAuth" in schemes
    assert "/api/v1/auth/register" in schema["paths"]
    assert "/api/v1/auth/login" in schema["paths"]
    assert "/api/v1/auth/me" in schema["paths"]
    assert "/api/v1/admin/users" in schema["paths"]
    assert "/api/v1/admin/documents" in schema["paths"]
