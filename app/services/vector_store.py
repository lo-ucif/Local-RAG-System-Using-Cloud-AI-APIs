"""Persistent ChromaDB vector store service built on `langchain-chroma`.

Stores chunked LangChain `Document` objects alongside their embeddings and
metadata in a persistent ChromaDB collection (`rag_documents` by default).
Reuses the Phase 05 embedding model from `app.services.embedding_service`.

Retrieval and LLM question-answering belong to later phases.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.core.config import PROJECT_ROOT, Settings, get_settings
from app.services.embedding_service import EmbeddingServiceError, get_embeddings_model

DEFAULT_COLLECTION_NAME = "rag_documents"
DEFAULT_PERSIST_DIR = "chroma_db"


class VectorStoreError(Exception):
    """Base exception for vector store failures."""


class InvalidVectorStoreInputError(VectorStoreError):
    """Raised when documents or vector store parameters are invalid."""


class VectorStoreInitializationError(VectorStoreError):
    """Raised when ChromaDB cannot be initialized or opened."""


class VectorStoreOperationError(VectorStoreError):
    """Raised when storing or inspecting documents in ChromaDB fails."""


@dataclass(frozen=True, slots=True)
class StorageResult:
    """Summary returned after storing document chunks in ChromaDB."""

    added_ids: list[str]
    skipped_ids: list[str]
    total_count: int


def _resolve_persist_dir(persist_directory: str | Path | None, settings: Settings) -> Path:
    raw_dir = persist_directory if persist_directory is not None else settings.chroma_persist_dir
    if isinstance(raw_dir, str) and not raw_dir.strip():
        raise InvalidVectorStoreInputError("persist_directory must not be empty.")
    path = Path(raw_dir).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def _resolve_collection_name(collection_name: str | None, settings: Settings) -> str:
    resolved = (
        settings.chroma_collection_name if collection_name is None else collection_name
    ).strip()
    if not resolved:
        raise InvalidVectorStoreInputError("collection_name must not be empty.")
    return resolved


def _sanitize_metadata(metadata: dict[str, Any] | None) -> dict[str, Any]:
    """Copy metadata and convert non-scalar values to Chroma-compatible types."""
    if not metadata:
        return {}

    sanitized: dict[str, Any] = {}
    for key, value in metadata.items():
        if value is None or isinstance(value, (str, int, float, bool)):
            sanitized[str(key)] = value
        elif isinstance(value, Path):
            sanitized[str(key)] = str(value)
        else:
            sanitized[str(key)] = json.dumps(value, default=str)
    return sanitized


def _validate_documents(documents: Sequence[Document]) -> list[Document]:
    if isinstance(documents, (str, bytes)) or not isinstance(documents, Sequence):
        raise InvalidVectorStoreInputError(
            "documents must be a sequence of LangChain Document objects, "
            f"got {type(documents).__name__}."
        )

    if not documents:
        raise InvalidVectorStoreInputError("Cannot store an empty list of documents.")

    validated: list[Document] = []
    for index, doc in enumerate(documents):
        if not isinstance(doc, Document):
            raise InvalidVectorStoreInputError(
                f"Expected Document at index {index}, got {type(doc).__name__}."
            )
        if not isinstance(doc.page_content, str):
            raise InvalidVectorStoreInputError(
                f"Document at index {index} has non-string page_content "
                f"({type(doc.page_content).__name__})."
            )
        if not doc.page_content.strip():
            raise InvalidVectorStoreInputError(
                f"Document at index {index} has empty or whitespace-only page_content."
            )
        validated.append(
            Document(
                page_content=doc.page_content,
                metadata=_sanitize_metadata(doc.metadata),
            )
        )
    return validated


def generate_chunk_id(document: Document) -> str:
    """Generate a stable, deterministic SHA-256 ID for a document chunk.

    Incorporates source identity, page number (when present), chunk index
    (when present), and chunk text so identical chunks always map to the same ID
    across repeated ingestion runs while distinct sources stay separate.
    """
    metadata = document.metadata or {}
    owner_id = str(metadata.get("owner_id", ""))
    source = str(metadata.get("file_path") or metadata.get("source") or "")
    page = str(metadata.get("page", ""))
    chunk_index = str(metadata.get("chunk_index", ""))
    payload = f"{owner_id}\0{source}\0{page}\0{chunk_index}\0{document.page_content}"
    return hashlib.sha256(payload.encode()).hexdigest()


def get_vector_store(
    *,
    collection_name: str | None = None,
    persist_directory: str | Path | None = None,
    embedding_function: Embeddings | None = None,
    settings: Settings | None = None,
) -> Chroma:
    """Initialize and return a persistent `Chroma` vector store instance.

    Reuses the Phase 05 HuggingFace embedding model via `get_embeddings_model()` when
    no explicit `embedding_function` is supplied.

    Args:
        collection_name: Chroma collection name. Defaults to `Settings.chroma_collection_name`
            (`rag_documents`).
        persist_directory: Local directory for persistent ChromaDB storage.
            Defaults to `Settings.chroma_persist_dir` (`./chroma_db`).
        embedding_function: Optional pre-initialized LangChain `Embeddings` instance
            (useful for dependency injection and testing).
        settings: Optional `Settings` override.

    Returns:
        Configured persistent `Chroma` vector store instance.

    Raises:
        InvalidVectorStoreInputError: If configuration values are invalid.
        EmbeddingServiceError: If the Phase 05 embedding model cannot be initialized.
        VectorStoreInitializationError: If ChromaDB fails to open or create the collection.
    """
    cfg = settings or get_settings()
    resolved_collection = _resolve_collection_name(collection_name, cfg)
    resolved_dir = _resolve_persist_dir(persist_directory, cfg)

    try:
        resolved_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise VectorStoreInitializationError(
            f"Could not create ChromaDB directory '{resolved_dir}': {exc}"
        ) from exc

    active_embeddings = (
        embedding_function if embedding_function is not None else get_embeddings_model(settings=cfg)
    )

    try:
        return Chroma(
            collection_name=resolved_collection,
            embedding_function=active_embeddings,
            persist_directory=str(resolved_dir),
        )
    except EmbeddingServiceError:
        raise
    except Exception as exc:
        raise VectorStoreInitializationError(
            f"Failed to initialize ChromaDB collection '{resolved_collection}' "
            f"at '{resolved_dir}': {exc}"
        ) from exc


def get_collection_count(vector_store: Chroma) -> int:
    """Return the number of records currently stored in the ChromaDB collection."""
    try:
        return int(vector_store._collection.count())
    except Exception as exc:
        raise VectorStoreOperationError(
            f"Failed to count documents in ChromaDB collection: {exc}"
        ) from exc


def add_documents_to_vector_store(
    documents: Sequence[Document],
    *,
    vector_store: Chroma | None = None,
    collection_name: str | None = None,
    persist_directory: str | Path | None = None,
    embedding_function: Embeddings | None = None,
    settings: Settings | None = None,
) -> StorageResult:
    """Persist chunked LangChain `Document` objects into ChromaDB without duplicates.

    Checks for existing deterministic chunk IDs before calling `add_documents`,
    so re-ingesting unchanged chunks avoids both duplicate records and redundant
    embedding API calls.

    Args:
        documents: Non-empty sequence of chunked LangChain `Document` objects.
        vector_store: Optional pre-initialized `Chroma` instance.
        collection_name: Optional collection override when initializing a store.
        persist_directory: Optional persistence directory override when initializing a store.
        embedding_function: Optional `Embeddings` override (defaults to Phase 05 model).
        settings: Optional `Settings` override.

    Returns:
        `StorageResult` containing newly added IDs, skipped duplicate IDs, and
        the resulting collection count.

    Raises:
        InvalidVectorStoreInputError: If input documents or parameters are invalid.
        EmbeddingServiceError: If embedding model initialization fails.
        VectorStoreInitializationError: If ChromaDB cannot be initialized.
        VectorStoreOperationError: If querying or inserting into ChromaDB fails.
    """
    validated_docs = _validate_documents(documents)
    store = vector_store or get_vector_store(
        collection_name=collection_name,
        persist_directory=persist_directory,
        embedding_function=embedding_function,
        settings=settings,
    )

    # Deduplicate within the incoming batch while preserving order.
    unique_by_id: dict[str, Document] = {}
    skipped_ids: list[str] = []
    for doc in validated_docs:
        chunk_id = generate_chunk_id(doc)
        if chunk_id in unique_by_id:
            skipped_ids.append(chunk_id)
        else:
            unique_by_id[chunk_id] = doc

    candidate_ids = list(unique_by_id.keys())

    try:
        existing_records = store.get(ids=candidate_ids, include=[])
    except Exception as exc:
        raise VectorStoreOperationError(
            f"Failed to check existing chunk IDs in ChromaDB: {exc}"
        ) from exc

    existing_ids = set(existing_records.get("ids") or [])

    new_docs: list[Document] = []
    new_ids: list[str] = []
    for chunk_id, doc in unique_by_id.items():
        if chunk_id in existing_ids:
            skipped_ids.append(chunk_id)
        else:
            new_ids.append(chunk_id)
            new_docs.append(doc)

    if new_docs:
        try:
            store.add_documents(documents=new_docs, ids=new_ids)
        except EmbeddingServiceError:
            raise
        except Exception as exc:
            raise VectorStoreOperationError(
                f"Failed to insert {len(new_docs)} document chunk(s) into ChromaDB: {exc}"
            ) from exc

    total_count = get_collection_count(store)
    return StorageResult(
        added_ids=new_ids,
        skipped_ids=skipped_ids,
        total_count=total_count,
    )
