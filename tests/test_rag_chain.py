"""Tests for Phase 08 — RAG Generation (Question Answering) pipeline."""

from __future__ import annotations

import math
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest
from groq import APIConnectionError, AuthenticationError, RateLimitError
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
from langchain_core.prompt_values import ChatPromptValue
from langchain_core.runnables import RunnableLambda

from app.core.config import Settings
from app.prompts.rag_prompt import get_rag_prompt
from app.services.document_loader import load_documents_from_directory
from app.services.llm_client import (
    InvalidAPIKeyError,
    LLMConnectionError,
    LLMRateLimitError,
    MissingAPIKeyError,
)
from app.services.rag_chain import (
    EMPTY_CONTEXT_MESSAGE,
    RAGGenerationError,
    RAGResponse,
    SourceDocument,
    answer_question,
    build_context,
    build_llm_runnable,
    extract_sources,
)
from app.services.retriever import InvalidQueryError, get_retriever
from app.services.text_splitter import split_documents
from app.services.vector_store import add_documents_to_vector_store, get_vector_store

FIXTURES_DIR = Path(__file__).parent / "fixtures"

VOCAB = (
    "chromadb",
    "vector",
    "database",
    "persistent",
    "embeddings",
    "metadata",
    "pdf",
    "pypdfloader",
    "page",
    "docx",
    "rag",
    "retrieval",
    "weather",
    "mars",
)


class SemanticFakeEmbeddings(Embeddings):
    """Deterministic bag-of-words L2-normalized embeddings for offline ChromaDB tests."""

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


def _seed_store(persist_dir: Path, embeddings: Embeddings) -> None:
    loaded = load_documents_from_directory(FIXTURES_DIR)
    extra = [
        Document(
            page_content=(
                "ChromaDB is a persistent vector database storing document chunks, "
                "embeddings, and metadata in the rag_documents collection."
            ),
            metadata={
                "source": str(persist_dir / "vector_db.txt"),
                "filename": "vector_db.txt",
                "file_path": str(persist_dir / "vector_db.txt"),
                "file_type": "txt",
            },
        ),
    ]
    chunks = split_documents([*loaded, *extra])
    store = get_vector_store(
        collection_name="rag_documents",
        persist_directory=persist_dir,
        embedding_function=embeddings,
    )
    add_documents_to_vector_store(chunks, vector_store=store)


class ContextCheckingLLM:
    """Offline fake LLM runnable that records prompts and mimics grounded behavior."""

    def __init__(self) -> None:
        self.received_prompts: list[str] = []

    def as_runnable(self) -> RunnableLambda[ChatPromptValue, AIMessage]:
        def _respond(prompt_value: ChatPromptValue) -> AIMessage:
            rendered = "\n".join(str(m.content) for m in prompt_value.to_messages())
            human_text = str(prompt_value.to_messages()[-1].content)
            question_part = human_text.split("Question:", maxsplit=1)[-1].lower()
            self.received_prompts.append(rendered)
            if "rag_documents collection" in rendered and "chromadb" in question_part:
                return AIMessage(
                    content=(
                        "ChromaDB stores document chunks, embeddings, and metadata in the "
                        "rag_documents collection [Source 1]."
                    )
                )
            return AIMessage(
                content=(
                    "I do not have enough information in the provided documents "
                    "to answer that question."
                )
            )

        return RunnableLambda(_respond)


def test_rag_prompt_contains_grounding_rules() -> None:
    prompt = get_rag_prompt()
    messages = prompt.format_messages(context="Sample context", question="Sample question")
    system_text = str(messages[0].content).lower()

    assert "only" in system_text
    assert "do not invent" in system_text
    assert "does not contain enough information" in system_text
    assert "same language" in system_text
    assert "concise" in system_text
    assert "Sample context" in str(messages[1].content)
    assert "Sample question" in str(messages[1].content)


def test_build_context_and_extract_sources_preserve_metadata() -> None:
    docs = [
        Document(
            page_content="First chunk text.",
            metadata={
                "filename": "guide.pdf",
                "source": "/docs/guide.pdf",
                "file_path": "/docs/guide.pdf",
                "file_type": "pdf",
                "page": 2,
                "chunk_index": 5,
            },
        )
    ]

    context = build_context(docs)
    assert "[Source 1: guide.pdf | Page 2]" in context
    assert "First chunk text." in context

    sources = extract_sources(docs)
    assert len(sources) == 1
    assert isinstance(sources[0], SourceDocument)
    assert sources[0].filename == "guide.pdf"
    assert sources[0].page == 2
    assert sources[0].chunk_index == 5

    # Ensure copied metadata cannot mutate caller Document
    sources[0].metadata["filename"] = "mutated.pdf"
    assert docs[0].metadata["filename"] == "guide.pdf"

    assert build_context([]) == EMPTY_CONTEXT_MESSAGE


def test_answer_question_uses_retrieved_context_and_returns_sources(tmp_path: Path) -> None:
    persist_dir = tmp_path / "chroma_db"
    embeddings = SemanticFakeEmbeddings()
    _seed_store(persist_dir, embeddings)
    retriever = get_retriever(
        collection_name="rag_documents",
        persist_directory=persist_dir,
        embedding_function=embeddings,
        top_k=3,
    )
    fake_llm = ContextCheckingLLM()

    question = "What collection does ChromaDB use to store embeddings and metadata?"
    response = answer_question(
        question,
        retriever=retriever,
        llm=fake_llm.as_runnable(),
    )

    assert isinstance(response, RAGResponse)
    assert response.question == question
    assert "rag_documents" in response.answer
    assert len(response.sources) == 3
    assert response.sources[0].filename == "vector_db.txt"
    assert len(response.retrieved_documents) == 3

    # Verify the LLM actually received the retrieved ChromaDB chunk inside its prompt
    assert len(fake_llm.received_prompts) == 1
    assert "ChromaDB is a persistent vector database" in fake_llm.received_prompts[0]
    assert "[Source 1: vector_db.txt]" in fake_llm.received_prompts[0]


def test_answer_question_admits_insufficient_context(tmp_path: Path) -> None:
    persist_dir = tmp_path / "chroma_db"
    embeddings = SemanticFakeEmbeddings()
    _seed_store(persist_dir, embeddings)
    retriever = get_retriever(
        collection_name="rag_documents",
        persist_directory=persist_dir,
        embedding_function=embeddings,
        top_k=3,
    )
    fake_llm = ContextCheckingLLM()

    response = answer_question(
        "What is the weather forecast on Mars tomorrow?",
        retriever=retriever,
        llm=fake_llm.as_runnable(),
    )

    assert "do not have enough information" in response.answer.lower()
    assert len(response.sources) == 3


@pytest.mark.parametrize("bad_question", ["", "   ", "\n\t  ", None, 42])
def test_empty_or_invalid_question_raises_error(bad_question: object) -> None:
    with pytest.raises(InvalidQueryError):
        answer_question(bad_question)  # type: ignore[arg-type]


def test_build_llm_runnable_reuses_phase_02_client_and_handles_missing_key() -> None:
    cfg = Settings(_env_file=None, LLM_PROVIDER="groq", GROQ_API_KEY=None)  # type: ignore[call-arg]
    runnable = build_llm_runnable(settings=cfg)
    prompt_val = get_rag_prompt().invoke({"context": "ctx", "question": "q"})

    with pytest.raises(MissingAPIKeyError):
        runnable.invoke(prompt_val)


def _mock_groq_response(status_code: int) -> httpx.Response:
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    return httpx.Response(status_code=status_code, request=req)


@pytest.mark.parametrize(
    ("sdk_error", "expected_error"),
    [
        (
            AuthenticationError("bad key", response=_mock_groq_response(401), body=None),
            InvalidAPIKeyError,
        ),
        (
            RateLimitError("rate limited", response=_mock_groq_response(429), body=None),
            LLMRateLimitError,
        ),
        (
            APIConnectionError(request=_mock_groq_response(503).request),
            LLMConnectionError,
        ),
    ],
)
def test_groq_api_errors_are_translated_via_phase_02_exceptions(
    sdk_error: Exception,
    expected_error: type[Exception],
) -> None:
    cfg = Settings(_env_file=None, LLM_PROVIDER="groq", GROQ_API_KEY="test-key")  # type: ignore[call-arg]
    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = sdk_error

    fake_retriever = MagicMock()
    fake_retriever.invoke.return_value = [
        Document(page_content="Context text.", metadata={"filename": "doc.txt"})
    ]

    with (
        patch("app.services.rag_chain.get_llm_client", return_value=mock_client),
        pytest.raises(expected_error),
    ):
        answer_question("What is this?", retriever=fake_retriever, settings=cfg)


def test_build_llm_runnable_pipes_with_str_output_parser() -> None:
    cfg = Settings(_env_file=None, LLM_PROVIDER="groq", GROQ_API_KEY="test-key")  # type: ignore[call-arg]
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="  Grounded answer.  "))]
    )

    fake_retriever = MagicMock()
    fake_retriever.invoke.return_value = [
        Document(page_content="Facts here.", metadata={"filename": "facts.txt", "page": 0})
    ]

    with patch("app.services.rag_chain.get_llm_client", return_value=mock_client):
        response = answer_question("Give me the facts.", retriever=fake_retriever, settings=cfg)

    assert response.answer == "Grounded answer."
    assert response.sources[0].filename == "facts.txt"
    assert response.sources[0].page == 0
    mock_client.chat.completions.create.assert_called_once()


def test_unexpected_generation_error_is_wrapped() -> None:
    fake_retriever = MagicMock()
    fake_retriever.invoke.return_value = [
        Document(page_content="Facts here.", metadata={"filename": "facts.txt"})
    ]
    broken_llm = RunnableLambda(lambda _: (_ for _ in ()).throw(RuntimeError("boom")))

    with pytest.raises(RAGGenerationError, match="boom"):
        answer_question("Test?", retriever=fake_retriever, llm=broken_llm)
