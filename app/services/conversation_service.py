"""Multi-turn conversational RAG service with session-isolated chat history.

Pipeline flow:
    User Question
        -> Session Manager (`BaseChatHistoryStore`)
        -> Chat History
        -> Question Rewriter (`contextual_prompt` | existing LLM | `StrOutputParser`)
        -> Standalone Question
        -> Existing Retriever (Phase 07 / ChromaDB Phase 06)
        -> Existing Context Builder (`build_context`, Phase 08)
        -> Existing RAG Generation Chain (`build_rag_generation_chain`, Phase 08)
        -> Update Chat History (only after generation succeeds)
        -> ConversationalRAGResponse (answer + standalone_question + sources)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable

from app.core.config import Settings, get_settings
from app.memory.chat_history import (
    BaseChatHistoryStore,
    InMemoryChatHistoryStore,
    SessionNotFoundError,
    to_langchain_messages,
)
from app.models.conversation import ConversationMessage, ConversationSession
from app.prompts.contextual_prompt import get_contextual_question_prompt
from app.services.embedding_service import EmbeddingServiceError
from app.services.llm_client import LLMClientError
from app.services.rag_chain import (
    RAGChainError,
    RAGGenerationError,
    SourceDocument,
    build_context,
    build_llm_runnable,
    build_rag_generation_chain,
    extract_sources,
)
from app.services.retriever import InvalidQueryError, RetrieverError, retrieve_documents
from app.services.vector_store import VectorStoreError


@dataclass(frozen=True, slots=True)
class ConversationalRAGResponse:
    """Output returned for a single conversational RAG turn."""

    session_id: str
    question: str
    standalone_question: str
    answer: str
    sources: list[SourceDocument]
    retrieved_documents: list[Document]


def _validate_question(question: object) -> str:
    if not isinstance(question, str):
        raise InvalidQueryError(f"Question must be a string, got {type(question).__name__}.")
    cleaned = question.strip()
    if not cleaned:
        raise InvalidQueryError("Question must not be empty or whitespace-only.")
    return cleaned


class ConversationService:
    """Coordinates isolated conversation sessions, rewriting, and RAG generation."""

    def __init__(
        self,
        *,
        history_store: BaseChatHistoryStore | None = None,
        settings: Settings | None = None,
        llm: Runnable[Any, Any] | None = None,
        retriever: BaseRetriever | None = None,
        vector_store: Chroma | None = None,
        rewrite_prompt: ChatPromptTemplate | None = None,
        rag_prompt: ChatPromptTemplate | None = None,
        max_history_messages: int | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        effective_limit = (
            self._settings.chat_history_limit
            if max_history_messages is None
            else max_history_messages
        )
        self._history_store = history_store or InMemoryChatHistoryStore(
            max_messages=effective_limit
        )
        self._llm = llm
        self._retriever = retriever
        self._vector_store = vector_store
        self._rewrite_prompt = rewrite_prompt or get_contextual_question_prompt()
        self._rag_prompt = rag_prompt

    @property
    def history_store(self) -> BaseChatHistoryStore:
        """Return the underlying chat history storage backend."""
        return self._history_store

    def _require_owned_session(
        self,
        session_id: str,
        owner_id: str | None = None,
    ) -> ConversationSession:
        session = self._history_store.get_session(session_id)
        if owner_id is not None and session.owner_id != owner_id:
            # Return SessionNotFoundError to prevent cross-user session enumeration (anti-IDOR).
            raise SessionNotFoundError(f"Conversation session '{session.session_id}' was not found.")
        return session

    def create_session(
        self,
        session_id: str | None = None,
        *,
        owner_id: str | None = None,
    ) -> ConversationSession:
        """Create a new isolated conversation session."""
        return self._history_store.create_session(session_id, owner_id=owner_id)

    def get_session(
        self,
        session_id: str,
        *,
        owner_id: str | None = None,
    ) -> ConversationSession:
        """Retrieve session metadata (raises `SessionNotFoundError` if missing or not owned)."""
        return self._require_owned_session(session_id, owner_id=owner_id)

    def list_sessions(self, *, owner_id: str | None = None) -> list[ConversationSession]:
        """List metadata for active conversation sessions (filtered by owner when given)."""
        return self._history_store.list_sessions(owner_id=owner_id)

    def get_history(
        self,
        session_id: str,
        *,
        limit: int | None = None,
        owner_id: str | None = None,
    ) -> list[ConversationMessage]:
        """Retrieve stored messages for an existing owned session."""
        session = self._require_owned_session(session_id, owner_id=owner_id)
        return self._history_store.get_messages(session.session_id, limit=limit)

    def clear_history(self, session_id: str, *, owner_id: str | None = None) -> None:
        """Clear all messages for an existing owned session without deleting it."""
        session = self._require_owned_session(session_id, owner_id=owner_id)
        self._history_store.clear_messages(session.session_id)

    def delete_session(self, session_id: str, *, owner_id: str | None = None) -> None:
        """Delete an existing owned session and its stored messages."""
        session = self._require_owned_session(session_id, owner_id=owner_id)
        self._history_store.delete_session(session.session_id)

    def _get_active_llm(self) -> Runnable[Any, Any]:
        if self._llm is not None:
            return self._llm
        return build_llm_runnable(settings=self._settings)

    def rewrite_question(
        self,
        question: str,
        history: list[ConversationMessage],
    ) -> str:
        """Rewrite a follow-up question into a standalone query using chat history.

        Skips the LLM call when `history` is empty to save latency and API tokens.
        """
        cleaned = _validate_question(question)
        if not history:
            return cleaned

        rewriter_chain = self._rewrite_prompt | self._get_active_llm() | StrOutputParser()
        lc_history = to_langchain_messages(history)

        try:
            rewritten = rewriter_chain.invoke(
                {"chat_history": lc_history, "question": cleaned}
            )
        except (LLMClientError, RAGChainError):
            raise
        except Exception as exc:
            raise RAGGenerationError(f"Failed to rewrite follow-up question: {exc}") from exc

        cleaned_rewrite = rewritten.strip()
        return cleaned_rewrite or cleaned

    def ask(
        self,
        session_id: str,
        question: str,
        *,
        owner_id: str | None = None,
        top_k: int | None = None,
        collection_name: str | None = None,
        persist_directory: str | Path | None = None,
        embedding_function: Embeddings | None = None,
    ) -> ConversationalRAGResponse:
        """Execute a full conversational RAG turn within an isolated session.

        Raises:
            InvalidSessionIdError: If `session_id` is empty or invalid.
            SessionNotFoundError: If the session does not exist.
            InvalidQueryError: If `question` is empty, whitespace-only, or not a string.
            EmbeddingServiceError: If query embedding fails.
            VectorStoreError: If ChromaDB initialization fails.
            RetrieverError: If retrieval fails.
            LLMClientError: If the configured cloud LLM API fails.
            RAGGenerationError: For unexpected failures during rewriting or generation.
        """
        # Validate session exists, belongs to caller, and question is non-empty before API calls.
        session = self._require_owned_session(session_id, owner_id=owner_id)
        cleaned_question = _validate_question(question)

        history = self._history_store.get_messages(session.session_id)
        standalone_question = self.rewrite_question(cleaned_question, history)

        # Reuse Phase 07 Retriever (backed by Phase 06 ChromaDB & Phase 05 embeddings)
        # with user-specific metadata filter when owner_id is provided.
        retrieved_docs = retrieve_documents(
            standalone_question,
            top_k=top_k,
            owner_id=owner_id,
            retriever=self._retriever,
            vector_store=self._vector_store,
            collection_name=collection_name,
            persist_directory=persist_directory,
            embedding_function=embedding_function,
            settings=self._settings,
        )

        # Reuse Phase 08 Context Builder, Generation Chain, and Source extraction.
        context = build_context(retrieved_docs)
        generation_chain = build_rag_generation_chain(
            llm=self._get_active_llm(),
            prompt=self._rag_prompt,
            settings=self._settings,
        )

        try:
            raw_answer = generation_chain.invoke(
                {"context": context, "question": standalone_question}
            )
        except (
            LLMClientError,
            RetrieverError,
            EmbeddingServiceError,
            VectorStoreError,
            RAGChainError,
        ):
            raise
        except Exception as exc:
            raise RAGGenerationError(f"Failed to generate conversational answer: {exc}") from exc

        answer = raw_answer.strip()
        sources = extract_sources(retrieved_docs)

        # Persist both messages ONLY after retrieval and generation succeed.
        self._history_store.add_message(session.session_id, "user", cleaned_question)
        self._history_store.add_message(
            session.session_id,
            "ai",
            answer,
            metadata={
                "standalone_question": standalone_question,
                "source_filenames": [s.filename for s in sources if s.filename],
            },
        )

        return ConversationalRAGResponse(
            session_id=session.session_id,
            question=cleaned_question,
            standalone_question=standalone_question,
            answer=answer,
            sources=sources,
            retrieved_documents=retrieved_docs,
        )
