"""Embedding generation service built on LangChain and HuggingFace Embeddings.

Uses `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions) by default so
embeddings work cleanly with Groq LLM generation without requiring any OpenAI
API key.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings

from app.core.config import Settings, get_settings

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_EMBEDDING_DIMENSION = 384


class EmbeddingServiceError(Exception):
    """Base exception for embedding generation failures."""


class EmbeddingInitializationError(EmbeddingServiceError):
    """Raised when the HuggingFace embedding model fails to load."""


class InvalidEmbeddingInputError(EmbeddingServiceError):
    """Raised when input documents or embedding configuration are invalid."""


@dataclass(frozen=True, slots=True)
class EmbeddedDocument:
    """Pairs an embedding vector with the original chunk content and metadata."""

    content: str
    vector: list[float]
    metadata: dict[str, Any]


@lru_cache(maxsize=4)
def _build_cached_huggingface_embeddings(
    model_name: str,
    normalize_embeddings: bool,
) -> HuggingFaceEmbeddings:
    try:
        return HuggingFaceEmbeddings(
            model_name=model_name,
            encode_kwargs={"normalize_embeddings": normalize_embeddings},
        )
    except Exception as exc:
        raise EmbeddingInitializationError(
            f"Failed to initialize HuggingFace embedding model '{model_name}': {exc}"
        ) from exc


def clear_embeddings_cache() -> None:
    """Clear the cached `HuggingFaceEmbeddings` model instances."""
    _build_cached_huggingface_embeddings.cache_clear()


def get_embeddings_model(
    model: str | None = None,
    *,
    settings: Settings | None = None,
    normalize_embeddings: bool = True,
) -> HuggingFaceEmbeddings:
    """Initialize and return a reusable `HuggingFaceEmbeddings` instance.

    No OpenAI API key is required. Model instances are cached to avoid reloading
    transformer weights on every request.

    Args:
        model: Optional HuggingFace model identifier. Defaults to
            `Settings.embedding_model` (`sentence-transformers/all-MiniLM-L6-v2`).
        settings: Optional `Settings` override (useful for testing).
        normalize_embeddings: Whether to L2-normalize output vectors (recommended
            for cosine similarity search).

    Returns:
        Configured `HuggingFaceEmbeddings` instance.

    Raises:
        InvalidEmbeddingInputError: If the model name is empty.
        EmbeddingInitializationError: If the model cannot be downloaded or loaded.
    """
    cfg = settings or get_settings()
    resolved_model = (cfg.embedding_model if model is None else model).strip()
    if not resolved_model:
        raise InvalidEmbeddingInputError("Embedding model name must not be empty.")

    return _build_cached_huggingface_embeddings(resolved_model, normalize_embeddings)


def _validate_documents(documents: Sequence[Document]) -> list[Document]:
    if isinstance(documents, (str, bytes)) or not isinstance(documents, Sequence):
        raise InvalidEmbeddingInputError(
            "documents must be a sequence of LangChain Document objects, "
            f"got {type(documents).__name__}."
        )

    if not documents:
        raise InvalidEmbeddingInputError("Cannot generate embeddings for an empty document list.")

    validated: list[Document] = []
    for index, doc in enumerate(documents):
        if not isinstance(doc, Document):
            raise InvalidEmbeddingInputError(
                f"Expected Document at index {index}, got {type(doc).__name__}."
            )
        if not isinstance(doc.page_content, str):
            raise InvalidEmbeddingInputError(
                f"Document at index {index} has non-string page_content "
                f"({type(doc.page_content).__name__})."
            )
        if not doc.page_content.strip():
            raise InvalidEmbeddingInputError(
                f"Document at index {index} has empty or whitespace-only page_content."
            )
        validated.append(doc)
    return validated


def _make_cache_key(model_name: str, text: str) -> str:
    return hashlib.sha256(f"{model_name}\0{text}".encode()).hexdigest()


def _compute_embeddings(
    embeddings_model: Embeddings,
    texts: list[str],
) -> list[list[float]]:
    try:
        vectors = embeddings_model.embed_documents(texts)
    except EmbeddingServiceError:
        raise
    except Exception as exc:
        raise EmbeddingServiceError(f"Unexpected error while generating embeddings: {exc}") from exc

    if len(vectors) != len(texts):
        raise EmbeddingServiceError(
            f"Embedding vector count mismatch: expected {len(texts)}, got {len(vectors)}."
        )
    return vectors


def generate_embeddings(
    documents: Sequence[Document],
    *,
    embeddings_model: Embeddings | None = None,
    model: str | None = None,
    settings: Settings | None = None,
    cache: dict[str, list[float]] | None = None,
) -> list[EmbeddedDocument]:
    """Generate embedding vectors for chunked LangChain `Document` objects.

    Each returned `EmbeddedDocument` preserves the exact content and a copy of
    the original document metadata alongside its vector. Identical chunk texts
    are deduplicated within the call (and optionally reused from `cache`).
    """
    validated_docs = _validate_documents(documents)
    active_model = embeddings_model or get_embeddings_model(model=model, settings=settings)

    model_name = (
        getattr(active_model, "model_name", None)
        or getattr(active_model, "model", None)
        or (model.strip() if isinstance(model, str) and model.strip() else None)
        or (settings or get_settings()).embedding_model
    )

    doc_keys = [_make_cache_key(model_name, doc.page_content) for doc in validated_docs]
    resolved_vectors: dict[str, list[float]] = {}
    texts_to_embed: list[str] = []
    keys_to_embed: list[str] = []

    for doc, key in zip(validated_docs, doc_keys, strict=True):
        if cache is not None and key in cache:
            resolved_vectors[key] = list(cache[key])
        elif key not in resolved_vectors:
            resolved_vectors[key] = []
            keys_to_embed.append(key)
            texts_to_embed.append(doc.page_content)

    if texts_to_embed:
        new_vectors = _compute_embeddings(active_model, texts_to_embed)
        for key, vector in zip(keys_to_embed, new_vectors, strict=True):
            vector_list = [float(x) for x in vector]
            resolved_vectors[key] = vector_list
            if cache is not None:
                cache[key] = list(vector_list)

    return [
        EmbeddedDocument(
            content=doc.page_content,
            vector=list(resolved_vectors[key]),
            metadata=dict(doc.metadata) if doc.metadata else {},
        )
        for doc, key in zip(validated_docs, doc_keys, strict=True)
    ]
