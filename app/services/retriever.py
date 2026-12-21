"""Semantic search and document retrieval service built on ChromaDB.

Reuses the persistent ChromaDB vector store (Phase 06) and its Phase 05
embedding model to retrieve the most relevant LangChain `Document` chunks for
a natural-language query via LangChain's `retriever.invoke(query)` API.

LLM generation and prompt orchestration belong to Phase 08.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from langchain_core.vectorstores import VectorStoreRetriever

from app.core.config import Settings, get_settings
from app.services.embedding_service import EmbeddingServiceError
from app.services.vector_store import VectorStoreError, get_vector_store

DEFAULT_SEARCH_TYPE = "similarity"
DEFAULT_TOP_K = 3
SUPPORTED_SEARCH_TYPES: frozenset[str] = frozenset({"similarity"})


class RetrieverError(Exception):
    """Base exception for retrieval and semantic search failures."""


class InvalidQueryError(RetrieverError):
    """Raised when a user query is missing, empty, or not a string."""


class InvalidRetrieverConfigError(RetrieverError):
    """Raised when retrieval configuration parameters are invalid."""


class RetrievalOperationError(RetrieverError):
    """Raised when querying the vector store fails unexpectedly."""


def _validate_query(query: object) -> str:
    if not isinstance(query, str):
        raise InvalidQueryError(
            f"Query must be a string, got {type(query).__name__}."
        )
    cleaned = query.strip()
    if not cleaned:
        raise InvalidQueryError("Query must not be empty or whitespace-only.")
    return cleaned


def _validate_top_k(top_k: object) -> int:
    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise InvalidRetrieverConfigError(
            f"top_k must be an integer, got {type(top_k).__name__}."
        )
    if top_k <= 0:
        raise InvalidRetrieverConfigError(f"top_k must be > 0, got {top_k}.")
    return top_k


def _validate_search_type(search_type: object) -> str:
    if not isinstance(search_type, str) or search_type.strip() not in SUPPORTED_SEARCH_TYPES:
        supported = ", ".join(sorted(SUPPORTED_SEARCH_TYPES))
        raise InvalidRetrieverConfigError(
            f"Unsupported search_type '{search_type}'. Supported types: {supported}."
        )
    return search_type.strip()


def get_retriever(
    *,
    top_k: int | None = None,
    search_type: str = DEFAULT_SEARCH_TYPE,
    owner_id: str | None = None,
    vector_store: Chroma | None = None,
    collection_name: str | None = None,
    persist_directory: str | Path | None = None,
    embedding_function: Embeddings | None = None,
    settings: Settings | None = None,
) -> VectorStoreRetriever:
    """Create a LangChain retriever backed by the persistent ChromaDB store.

    Reuses Phase 06's `get_vector_store()` (and therefore Phase 05's embedding
    model) when no pre-initialized `vector_store` is supplied.

    Args:
        top_k: Maximum number of chunks to retrieve (default: `Settings.retrieval_top_k` = 3).
        search_type: ChromaDB search strategy (default: `"similarity"`).
        vector_store: Optional pre-initialized `Chroma` instance.
        collection_name: Optional Chroma collection override (default: `rag_documents`).
        persist_directory: Optional persistence directory override (default: `./chroma_db`).
        embedding_function: Optional `Embeddings` override for dependency injection/testing.
        settings: Optional `Settings` override.

    Returns:
        Configured `VectorStoreRetriever`.

    Raises:
        InvalidRetrieverConfigError: If `top_k` or `search_type` are invalid.
        EmbeddingServiceError: If Phase 05 embedding initialization fails.
        VectorStoreError: If ChromaDB initialization fails.
    """
    cfg = settings or get_settings()
    resolved_k = _validate_top_k(cfg.retrieval_top_k if top_k is None else top_k)
    resolved_search_type = _validate_search_type(search_type)

    store = vector_store or get_vector_store(
        collection_name=collection_name,
        persist_directory=persist_directory,
        embedding_function=embedding_function,
        settings=cfg,
    )

    search_kwargs: dict[str, object] = {"k": resolved_k}
    if owner_id is not None:
        search_kwargs["filter"] = {"owner_id": owner_id}

    return store.as_retriever(
        search_type=resolved_search_type,
        search_kwargs=search_kwargs,
    )


def retrieve_documents(
    query: str,
    *,
    top_k: int | None = None,
    search_type: str = DEFAULT_SEARCH_TYPE,
    owner_id: str | None = None,
    vector_store: Chroma | None = None,
    retriever: BaseRetriever | None = None,
    collection_name: str | None = None,
    persist_directory: str | Path | None = None,
    embedding_function: Embeddings | None = None,
    settings: Settings | None = None,
) -> list[Document]:
    """Retrieve the most semantically relevant document chunks for a query.

    Executes semantic similarity search through LangChain's modern
    `retriever.invoke(query)` interface while preserving document metadata.

    Args:
        query: Natural-language user query.
        top_k: Number of top matching chunks to return (default: 3).
        search_type: Search mode (default: `"similarity"`).
        vector_store: Optional pre-initialized `Chroma` instance.
        retriever: Optional pre-initialized LangChain `BaseRetriever`.
        collection_name: Optional Chroma collection override.
        persist_directory: Optional persistence directory override.
        embedding_function: Optional `Embeddings` override for testing/DI.
        settings: Optional `Settings` override.

    Returns:
        List of matching LangChain `Document` objects with preserved metadata.

    Raises:
        InvalidQueryError: If `query` is empty, whitespace-only, or not a string.
        InvalidRetrieverConfigError: If `top_k` or `search_type` are invalid.
        EmbeddingServiceError: If query embedding generation fails.
        VectorStoreError: If ChromaDB cannot be initialized.
        RetrievalOperationError: If semantic search fails unexpectedly.
    """
    cleaned_query = _validate_query(query)
    if retriever is not None and owner_id is not None:
        # When an explicit retriever is injected alongside owner_id, filter results defensively
        # if it wraps a vector store that wasn't already configured with a filter.
        active_retriever = retriever
    else:
        active_retriever = retriever or get_retriever(
            top_k=top_k,
            search_type=search_type,
            owner_id=owner_id,
            vector_store=vector_store,
            collection_name=collection_name,
            persist_directory=persist_directory,
            embedding_function=embedding_function,
            settings=settings,
        )

    try:
        results = active_retriever.invoke(cleaned_query)
    except (EmbeddingServiceError, VectorStoreError, RetrieverError):
        raise
    except Exception as exc:
        raise RetrievalOperationError(
            f"Semantic search failed for query '{cleaned_query}': {exc}"
        ) from exc

    if owner_id is not None and retriever is not None:
        results = [doc for doc in results if doc.metadata.get("owner_id") == owner_id]

    return [
        Document(
            page_content=doc.page_content,
            metadata=dict(doc.metadata) if doc.metadata else {},
        )
        for doc in results
    ]


def format_retrieved_documents(documents: Sequence[Document]) -> str:
    """Format retrieved documents and their metadata for readable display."""
    if not documents:
        return "No relevant documents found."

    sections: list[str] = []
    for rank, doc in enumerate(documents, start=1):
        meta = doc.metadata or {}
        meta_parts = [f"{key}={value}" for key, value in meta.items()]
        meta_summary = ", ".join(meta_parts) if meta_parts else "none"
        sections.append(
            f"[{rank}] Metadata: {meta_summary}\n"
            f"Content:\n{doc.page_content}"
        )
    return "\n\n---\n\n".join(sections)
