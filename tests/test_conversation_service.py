"""Tests for Phase 09 — Conversation Memory & Chat History."""

from __future__ import annotations

import math
import re
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import pytest
from groq import AuthenticationError
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
from langchain_core.prompt_values import ChatPromptValue
from langchain_core.runnables import RunnableLambda

from app.core.config import Settings
from app.memory.chat_history import (
    InMemoryChatHistoryStore,
    InvalidHistoryConfigError,
    InvalidSessionIdError,
    PostgresChatHistoryStore,
    SessionAlreadyExistsError,
    SessionNotFoundError,
)
from app.services.conversation_service import (
    ConversationalRAGResponse,
    ConversationService,
)
from app.services.llm_client import InvalidAPIKeyError
from app.services.rag_chain import RAGGenerationError
from app.services.retriever import InvalidQueryError, get_retriever
from app.services.vector_store import add_documents_to_vector_store, get_vector_store

VOCAB = (
    "chromadb",
    "collection",
    "rag_documents",
    "vector",
    "database",
    "pdf",
    "pypdfloader",
    "page",
    "metadata",
    "docx",
)


class SemanticFakeEmbeddings(Embeddings):
    """Deterministic L2-normalized bag-of-words embeddings for offline ChromaDB tests."""

    def _embed(self, text: str) -> list[float]:
        tokens = set(re.findall(r"[a-z0-9_]+", text.lower()))
        vec = [1.0 if word in tokens else 0.0 for word in VOCAB]
        norm = math.sqrt(sum(x * x for x in vec))
        if norm == 0.0:
            return [1.0 / math.sqrt(len(VOCAB))] * len(VOCAB)
        return [x / norm for x in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class FakeConversationalLLM:
    """Offline fake LLM handling both contextual rewriting and grounded QA prompts."""

    def __init__(self) -> None:
        self.rewrite_calls: list[str] = []
        self.answer_calls: list[str] = []

    def as_runnable(self) -> RunnableLambda[ChatPromptValue, AIMessage]:
        def _invoke(prompt_value: ChatPromptValue) -> AIMessage:
            messages = prompt_value.to_messages()
            system_text = str(messages[0].content)
            rendered = "\n".join(str(m.content) for m in messages)

            if "rewrite the latest question" in system_text.lower():
                latest_q = str(messages[-1].content)
                self.rewrite_calls.append(rendered)
                if "it" in latest_q.lower() and "chromadb" in rendered.lower():
                    return AIMessage(content="Which collection does ChromaDB use?")
                if "it" in latest_q.lower() and "pypdfloader" in rendered.lower():
                    return AIMessage(content="Does PyPDFLoader preserve page metadata?")
                return AIMessage(content=latest_q)

            self.answer_calls.append(rendered)
            human_text = str(messages[-1].content)
            question_text = human_text.split("Question:", maxsplit=1)[-1].lower()
            if "collection" in question_text and "rag_documents" in rendered:
                return AIMessage(content="ChromaDB uses the rag_documents collection [Source 1].")
            if "chromadb" in question_text and "chromadb" in rendered.lower():
                return AIMessage(content="ChromaDB is a persistent vector database [Source 1].")
            if "pypdfloader" in question_text and "pypdfloader" in rendered.lower():
                return AIMessage(content="PyPDFLoader loads PDFs and preserves page metadata [Source 1].")
            return AIMessage(content="I do not have enough information in the provided documents.")

        return RunnableLambda(_invoke)


def _build_service(tmp_path: Path, *, max_history_messages: int = 10) -> tuple[ConversationService, FakeConversationalLLM]:
    persist_dir = tmp_path / "chroma_db"
    embeddings = SemanticFakeEmbeddings()
    docs = [
        Document(
            page_content="ChromaDB is a persistent vector database using the rag_documents collection.",
            metadata={
                "source": str(persist_dir / "chroma.txt"),
                "filename": "chroma.txt",
                "file_path": str(persist_dir / "chroma.txt"),
                "file_type": "txt",
                "chunk_index": 0,
            },
        ),
        Document(
            page_content="PyPDFLoader loads PDF files and preserves page metadata for each page.",
            metadata={
                "source": str(persist_dir / "pdf.pdf"),
                "filename": "pdf.pdf",
                "file_path": str(persist_dir / "pdf.pdf"),
                "file_type": "pdf",
                "page": 0,
                "chunk_index": 0,
            },
        ),
    ]
    store = get_vector_store(
        collection_name="rag_documents",
        persist_directory=persist_dir,
        embedding_function=embeddings,
    )
    add_documents_to_vector_store(docs, vector_store=store)
    retriever = get_retriever(vector_store=store, top_k=1)

    fake_llm = FakeConversationalLLM()
    service = ConversationService(
        history_store=InMemoryChatHistoryStore(max_messages=max_history_messages),
        llm=fake_llm.as_runnable(),
        retriever=retriever,
    )
    return service, fake_llm


def test_create_session_and_duplicate_rejection(tmp_path: Path) -> None:
    service, _ = _build_service(tmp_path)

    auto_session = service.create_session()
    assert auto_session.session_id
    assert auto_session.message_count == 0

    explicit = service.create_session("user-alpha")
    assert explicit.session_id == "user-alpha"
    assert len(service.list_sessions()) == 2

    with pytest.raises(SessionAlreadyExistsError):
        service.create_session("user-alpha")


def test_multi_turn_contextual_followup_and_sources(tmp_path: Path) -> None:
    service, fake_llm = _build_service(tmp_path)
    session = service.create_session("chroma-session")

    # Turn 1: No history yet -> question rewriter LLM call MUST be skipped.
    first = service.ask(session.session_id, "What is ChromaDB?")
    assert isinstance(first, ConversationalRAGResponse)
    assert first.standalone_question == "What is ChromaDB?"
    assert len(fake_llm.rewrite_calls) == 0
    assert "persistent vector database" in first.answer.lower()
    assert first.sources[0].filename == "chroma.txt"

    # Turn 2: Ambiguous follow-up -> rewritten using session history before retrieval.
    second = service.ask(session.session_id, "Which collection does it use?")
    assert len(fake_llm.rewrite_calls) == 1
    assert second.standalone_question == "Which collection does ChromaDB use?"
    assert "rag_documents" in second.answer
    assert second.sources[0].filename == "chroma.txt"

    # Verify stored history contains all 4 messages in order (user, ai, user, ai).
    history = service.get_history(session.session_id)
    assert [m.role for m in history] == ["user", "ai", "user", "ai"]
    assert history[0].content == "What is ChromaDB?"
    assert history[2].content == "Which collection does it use?"
    assert history[3].metadata["standalone_question"] == "Which collection does ChromaDB use?"
    assert history[3].metadata["source_filenames"] == ["chroma.txt"]


def test_sessions_remain_strictly_isolated(tmp_path: Path) -> None:
    service, _ = _build_service(tmp_path)
    session_a = service.create_session("session-a")
    session_b = service.create_session("session-b")

    service.ask(session_a.session_id, "What is ChromaDB?")
    service.ask(session_b.session_id, "How does PyPDFLoader work?")

    followup_a = service.ask(session_a.session_id, "Which collection does it use?")
    followup_b = service.ask(session_b.session_id, "Does it preserve page metadata?")

    assert followup_a.standalone_question == "Which collection does ChromaDB use?"
    assert followup_a.sources[0].filename == "chroma.txt"

    assert followup_b.standalone_question == "Does PyPDFLoader preserve page metadata?"
    assert followup_b.sources[0].filename == "pdf.pdf"

    assert len(service.get_history("session-a")) == 4
    assert len(service.get_history("session-b")) == 4


def test_history_limit_and_retrieval_slicing(tmp_path: Path) -> None:
    service, _ = _build_service(tmp_path, max_history_messages=4)
    session = service.create_session("limited-session")

    for idx in range(1, 4):
        service.ask(session.session_id, f"What is ChromaDB? (turn {idx})")

    history = service.get_history(session.session_id)
    assert len(history) == 4
    # Oldest turn (turn 1) must have been evicted, keeping turns 2 and 3.
    assert "turn 2" in history[0].content
    assert "turn 3" in history[2].content

    latest_two = service.get_history(session.session_id, limit=2)
    assert len(latest_two) == 2
    assert "turn 3" in latest_two[0].content

    # Returned messages must be copies so callers cannot mutate stored history.
    latest_two[0].content = "MUTATED"
    assert "turn 3" in service.get_history(session.session_id, limit=2)[0].content


def test_clear_and_delete_session(tmp_path: Path) -> None:
    service, _ = _build_service(tmp_path)
    session = service.create_session("temp-session")
    service.ask(session.session_id, "What is ChromaDB?")
    assert len(service.get_history(session.session_id)) == 2

    service.clear_history(session.session_id)
    assert service.get_history(session.session_id) == []
    assert service.get_session(session.session_id).message_count == 0

    service.delete_session(session.session_id)
    with pytest.raises(SessionNotFoundError):
        service.get_history(session.session_id)


def test_empty_questions_missing_sessions_and_invalid_config(tmp_path: Path) -> None:
    service, _ = _build_service(tmp_path)
    service.create_session("valid")

    with pytest.raises(SessionNotFoundError):
        service.ask("does-not-exist", "What is ChromaDB?")

    with pytest.raises(InvalidSessionIdError):
        service.create_session("   ")

    for bad_q in ["", "   ", "\n\t", None]:
        with pytest.raises(InvalidQueryError):
            service.ask("valid", bad_q)  # type: ignore[arg-type]

    with pytest.raises(InvalidHistoryConfigError):
        InMemoryChatHistoryStore(max_messages=0)


def test_api_errors_propagate_without_corrupting_chat_history(tmp_path: Path) -> None:
    cfg = Settings(_env_file=None, LLM_PROVIDER="groq", GROQ_API_KEY="test-key")  # type: ignore[call-arg]
    mock_client = MagicMock()
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    mock_client.chat.completions.create.side_effect = AuthenticationError(
        "invalid key",
        response=httpx.Response(401, request=req),
        body=None,
    )

    fake_retriever = MagicMock()
    fake_retriever.invoke.return_value = [
        Document(page_content="ChromaDB context.", metadata={"filename": "chroma.txt"})
    ]

    service = ConversationService(settings=cfg, retriever=fake_retriever)
    service.create_session("err-session")

    with (
        patch("app.services.rag_chain.get_llm_client", return_value=mock_client),
        pytest.raises(InvalidAPIKeyError),
    ):
        service.ask("err-session", "What is ChromaDB?")

    # Failed turn must NOT leave an unanswered user message behind.
    assert service.get_history("err-session") == []


def test_unexpected_rewrite_error_is_wrapped(tmp_path: Path) -> None:
    service, _ = _build_service(tmp_path)
    service.create_session("rewrite-err")
    service.ask("rewrite-err", "What is ChromaDB?")

    broken_llm = RunnableLambda(lambda _: (_ for _ in ()).throw(RuntimeError("rewrite boom")))
    broken_service = ConversationService(
        history_store=service.history_store,
        llm=broken_llm,
        retriever=MagicMock(return_value=[]),
    )
    with pytest.raises(RAGGenerationError, match="rewrite boom"):
        broken_service.ask("rewrite-err", "Tell me more about it?")


def test_postgres_store_persists_sessions_and_messages(tmp_path: Path) -> None:
    from app.core.database import get_session_factory, init_db

    db_url = f"sqlite:///{(tmp_path / 'chat_store.db').resolve().as_posix()}"
    init_db(db_url)
    pg_store = PostgresChatHistoryStore(
        session_factory=get_session_factory(db_url),
        max_messages=4,
    )
    session = pg_store.create_session("pg-s1")
    assert session.session_id == "pg-s1"
    assert pg_store.session_exists("pg-s1") is True

    for i in range(1, 4):
        pg_store.add_message("pg-s1", "user", f"Q{i}")
        pg_store.add_message("pg-s1", "ai", f"A{i}", metadata={"turn": i})

    # History limit (4) should keep only turns 2 and 3.
    messages = pg_store.get_messages("pg-s1")
    assert [m.content for m in messages] == ["Q2", "A2", "Q3", "A3"]
    assert messages[1].metadata["turn"] == 2

    pg_store.clear_messages("pg-s1")
    assert pg_store.get_messages("pg-s1") == []

    pg_store.delete_session("pg-s1")
    assert pg_store.session_exists("pg-s1") is False
