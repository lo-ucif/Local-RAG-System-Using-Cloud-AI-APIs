"""RAG question-answering chain built with modern LangChain LCEL.

Pipeline flow:
    User Question
        -> Retriever (Phase 07 / ChromaDB Phase 06)
        -> Context Builder
        -> ChatPromptTemplate (`app.prompts.rag_prompt`)
        -> Existing Cloud LLM Client (Phase 02)
        -> StrOutputParser
        -> Final Answer + Sources
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    RateLimitError,
)
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompt_values import ChatPromptValue
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable, RunnableLambda

from app.core.config import Settings, get_settings
from app.prompts.rag_prompt import get_rag_prompt
from app.services.embedding_service import EmbeddingServiceError
from app.services.llm_client import (
    InvalidAPIKeyError,
    LLMClientError,
    LLMConnectionError,
    LLMRateLimitError,
    get_llm_client,
)
from app.services.retriever import RetrieverError, retrieve_documents
from app.services.vector_store import VectorStoreError

EMPTY_CONTEXT_MESSAGE = "No relevant context was retrieved from the document store."


class RAGChainError(Exception):
    """Base exception for RAG generation pipeline failures."""


class RAGGenerationError(RAGChainError):
    """Raised when the RAG generation chain fails to produce an answer."""


@dataclass(frozen=True, slots=True)
class SourceDocument:
    """Structured source citation derived from a retrieved `Document`."""

    filename: str | None
    source: str | None
    file_path: str | None
    file_type: str | None
    page: int | None
    chunk_index: int | None
    metadata: dict[str, Any]


@dataclass(frozen=True, slots=True)
class RAGResponse:
    """Final output returned by the RAG question-answering pipeline."""

    question: str
    answer: str
    sources: list[SourceDocument]
    retrieved_documents: list[Document]


def build_context(documents: Sequence[Document]) -> str:
    """Combine retrieved LangChain `Document` chunks into a labeled context block."""
    if not documents:
        return EMPTY_CONTEXT_MESSAGE

    blocks: list[str] = []
    for idx, doc in enumerate(documents, start=1):
        meta = doc.metadata or {}
        label = str(meta.get("filename") or meta.get("source") or f"document-{idx}")
        page = meta.get("page")
        header = f"[Source {idx}: {label} | Page {page}]" if page is not None else f"[Source {idx}: {label}]"
        blocks.append(f"{header}\n{doc.page_content.strip()}")

    return "\n\n---\n\n".join(blocks)


def extract_sources(documents: Sequence[Document]) -> list[SourceDocument]:
    """Extract structured, immutable source citations from retrieved documents."""
    sources: list[SourceDocument] = []
    for doc in documents:
        meta = dict(doc.metadata) if doc.metadata else {}
        page = meta.get("page")
        chunk_index = meta.get("chunk_index")
        sources.append(
            SourceDocument(
                filename=str(meta["filename"]) if meta.get("filename") is not None else None,
                source=str(meta["source"]) if meta.get("source") is not None else None,
                file_path=str(meta["file_path"]) if meta.get("file_path") is not None else None,
                file_type=str(meta["file_type"]) if meta.get("file_type") is not None else None,
                page=page if isinstance(page, int) and not isinstance(page, bool) else None,
                chunk_index=(
                    chunk_index
                    if isinstance(chunk_index, int) and not isinstance(chunk_index, bool)
                    else None
                ),
                metadata=meta,
            )
        )
    return sources


def _to_provider_messages(messages: Sequence[BaseMessage]) -> list[dict[str, str]]:
    role_map = {
        "system": "system",
        "human": "user",
        "user": "user",
        "ai": "assistant",
        "assistant": "assistant",
    }
    converted: list[dict[str, str]] = []
    for message in messages:
        if isinstance(message, SystemMessage):
            role = "system"
        elif isinstance(message, HumanMessage):
            role = "user"
        elif isinstance(message, AIMessage):
            role = "assistant"
        else:
            role = role_map.get(message.type, "user")
        converted.append({"role": role, "content": str(message.content)})
    return converted


def build_llm_runnable(
    settings: Settings | None = None,
    *,
    temperature: float = 0.0,
    max_tokens: int = 512,
) -> Runnable[ChatPromptValue, AIMessage]:
    """Wrap the Phase 02 cloud LLM client as a LangChain `Runnable`.

    Reuses `app.services.llm_client.get_llm_client()` so no duplicate LLM client
    or credential configuration is created.
    """
    cfg = settings or get_settings()

    def _invoke(prompt_value: ChatPromptValue) -> AIMessage:
        client = get_llm_client(cfg)
        provider_messages = _to_provider_messages(prompt_value.to_messages())

        try:
            response = client.chat.completions.create(
                model=cfg.llm_model,
                messages=provider_messages,  # type: ignore[arg-type]
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except AuthenticationError as exc:
            raise InvalidAPIKeyError(
                f"Invalid API key for provider '{cfg.llm_provider}'. "
                "Verify GROQ_API_KEY in your .env file."
            ) from exc
        except RateLimitError as exc:
            raise LLMRateLimitError(
                f"Rate limit reached for provider '{cfg.llm_provider}'. "
                "Please wait and try again."
            ) from exc
        except (APIConnectionError, APITimeoutError) as exc:
            raise LLMConnectionError(
                f"Could not connect to provider '{cfg.llm_provider}': {exc}"
            ) from exc
        except APIStatusError as exc:
            raise LLMClientError(
                f"API error from '{cfg.llm_provider}' (status {exc.status_code}): {exc.message}"
            ) from exc

        content = response.choices[0].message.content if response.choices else None
        if not content or not content.strip():
            raise LLMClientError(
                f"Empty response received from provider '{cfg.llm_provider}'."
            )
        return AIMessage(content=content.strip())

    return RunnableLambda(_invoke)


def build_rag_generation_chain(
    *,
    llm: Runnable[Any, Any] | None = None,
    prompt: ChatPromptTemplate | None = None,
    settings: Settings | None = None,
    temperature: float = 0.0,
    max_tokens: int = 512,
) -> Runnable[dict[str, str], str]:
    """Compose the LCEL chain: `ChatPromptTemplate | Existing LLM | StrOutputParser`."""
    active_prompt = prompt or get_rag_prompt()
    active_llm = llm or build_llm_runnable(
        settings=settings,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return active_prompt | active_llm | StrOutputParser()


def answer_question(
    question: str,
    *,
    top_k: int | None = None,
    retriever: BaseRetriever | None = None,
    vector_store: Chroma | None = None,
    llm: Runnable[Any, Any] | None = None,
    prompt: ChatPromptTemplate | None = None,
    collection_name: str | None = None,
    persist_directory: str | Path | None = None,
    embedding_function: Embeddings | None = None,
    settings: Settings | None = None,
    temperature: float = 0.0,
    max_tokens: int = 512,
) -> RAGResponse:
    """Execute the complete RAG pipeline for a user question.

    Retrieves the top relevant chunks from ChromaDB (Phase 07), builds a
    labeled context block, runs `ChatPromptTemplate | Existing LLM | StrOutputParser`,
    and returns the answer alongside structured source metadata.

    Raises:
        InvalidQueryError: If `question` is empty, whitespace-only, or not a string.
        EmbeddingServiceError: If embedding generation fails.
        VectorStoreError: If ChromaDB initialization fails.
        RetrieverError: If retrieval fails.
        LLMClientError: If the configured cloud LLM API fails (auth, rate limit, network, etc.).
        RAGGenerationError: For unexpected failures during generation.
    """
    # Phase 07 validates non-empty query and retrieves top-K documents from ChromaDB.
    retrieved_docs = retrieve_documents(
        question,
        top_k=top_k,
        vector_store=vector_store,
        retriever=retriever,
        collection_name=collection_name,
        persist_directory=persist_directory,
        embedding_function=embedding_function,
        settings=settings,
    )
    cleaned_question = question.strip()
    context = build_context(retrieved_docs)

    chain = build_rag_generation_chain(
        llm=llm,
        prompt=prompt,
        settings=settings,
        temperature=temperature,
        max_tokens=max_tokens,
    )

    try:
        raw_answer = chain.invoke({"context": context, "question": cleaned_question})
    except (LLMClientError, RetrieverError, EmbeddingServiceError, VectorStoreError, RAGChainError):
        raise
    except Exception as exc:
        raise RAGGenerationError(f"Failed to generate RAG answer: {exc}") from exc

    return RAGResponse(
        question=cleaned_question,
        answer=raw_answer.strip(),
        sources=extract_sources(retrieved_docs),
        retrieved_documents=retrieved_docs,
    )
