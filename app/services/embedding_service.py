"""Embedding generation service built on LangChain and OpenAI Embeddings.

Transforms chunked LangChain `Document` objects into numerical vector
representations while preserving each chunk's text and metadata relationship
for downstream vector storage (Phase 06).
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    OpenAIError,
    RateLimitError,
)
from pydantic import SecretStr

from app.core.config import Settings, get_settings

DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"


class EmbeddingServiceError(Exception):
    """Base exception for embedding generation failures."""


class MissingEmbeddingAPIKeyError(EmbeddingServiceError):
    """Raised when OPENAI_API_KEY is missing or empty."""


class InvalidEmbeddingAPIKeyError(EmbeddingServiceError):
    """Raised when OpenAI rejects the configured API key."""


class EmbeddingRateLimitError(EmbeddingServiceError):
    """Raised when OpenAI rejects a request due to rate limiting."""


class EmbeddingConnectionError(EmbeddingServiceError):
    """Raised when a network or timeout error prevents reaching OpenAI."""


class InvalidEmbeddingInputError(EmbeddingServiceError):
    """Raised when input documents or embedding configuration are invalid."""


@dataclass(frozen=True, slots=True)
class EmbeddedDocument:
    """Pairs an embedding vector with the original chunk content and metadata."""

    content: str
    vector: list[float]
    metadata: dict[str, Any]


@lru_cache(maxsize=4)
def _build_cached_openai_embeddings(
    model: str,
    api_key: str,
    request_timeout: float | None,
    max_retries: int,
) -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model=model,
        openai_api_key=SecretStr(api_key),
        request_timeout=request_timeout,
        max_retries=max_retries,
    )


def clear_embeddings_cache() -> None:
    """Clear the cached `OpenAIEmbeddings` client instances."""
    _build_cached_openai_embeddings.cache_clear()


def get_embeddings_model(
    model: str | None = None,
    *,
    settings: Settings | None = None,
    request_timeout: float | None = 30.0,
    max_retries: int = 2,
) -> OpenAIEmbeddings:
    """Initialize and return a reusable `OpenAIEmbeddings` client.

    API credentials are always read from environment configuration via `Settings`.
    Client instances are cached by model and configuration to avoid rebuilding
    HTTP clients on every call.

    Args:
        model: Optional embedding model name. Defaults to `Settings.embedding_model`
            (`text-embedding-3-small`).
        settings: Optional `Settings` override (useful for testing).
        request_timeout: Request timeout in seconds passed to the OpenAI client.
        max_retries: Number of automatic retries for transient API errors.

    Returns:
        Configured `OpenAIEmbeddings` instance.

    Raises:
        InvalidEmbeddingInputError: If the model name is empty.
        MissingEmbeddingAPIKeyError: If `OPENAI_API_KEY` is not set.
    """
    cfg = settings or get_settings()
    resolved_model = (cfg.embedding_model if model is None else model).strip()
    if not resolved_model:
        raise InvalidEmbeddingInputError("Embedding model name must not be empty.")

    api_key = cfg.get_api_key_for_provider("openai")
    if not api_key:
        raise MissingEmbeddingAPIKeyError(
            "Missing OPENAI_API_KEY. Set OPENAI_API_KEY in your local .env file "
            "before generating embeddings."
        )

    return _build_cached_openai_embeddings(
        resolved_model,
        api_key,
        request_timeout,
        max_retries,
    )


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
    digest = hashlib.sha256(f"{model_name}\0{text}".encode()).hexdigest()
    return digest


def _call_embeddings_api(
    embeddings_model: Embeddings,
    texts: list[str],
) -> list[list[float]]:
    try:
        vectors = embeddings_model.embed_documents(texts)
    except AuthenticationError as exc:
        raise InvalidEmbeddingAPIKeyError(
            "Invalid OPENAI_API_KEY. Verify OPENAI_API_KEY in your local .env file."
        ) from exc
    except RateLimitError as exc:
        raise EmbeddingRateLimitError(
            "OpenAI embedding rate limit reached. Please wait and try again."
        ) from exc
    except (APIConnectionError, APITimeoutError) as exc:
        raise EmbeddingConnectionError(
            f"Could not connect to the OpenAI embeddings API: {exc}"
        ) from exc
    except APIStatusError as exc:
        raise EmbeddingServiceError(
            f"OpenAI embeddings API error (status {exc.status_code}): {exc.message}"
        ) from exc
    except OpenAIError as exc:
        raise EmbeddingServiceError(f"OpenAI embeddings error: {exc}") from exc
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
    are deduplicated within the call (and optionally reused from `cache`) to
    avoid redundant API requests.

    Args:
        documents: Non-empty sequence of chunked LangChain `Document` objects.
        embeddings_model: Optional pre-initialized LangChain `Embeddings` instance
            (useful for dependency injection and testing).
        model: Optional embedding model override when initializing the default client.
        settings: Optional `Settings` override.
        cache: Optional mutable dictionary used to reuse previously computed vectors
            across calls, keyed by a SHA-256 hash of `(model_name, content)`.

    Returns:
        List of `EmbeddedDocument` instances in the same order as `documents`.

    Raises:
        InvalidEmbeddingInputError: If inputs or model configuration are invalid.
        MissingEmbeddingAPIKeyError: If `OPENAI_API_KEY` is missing when creating a client.
        InvalidEmbeddingAPIKeyError: If OpenAI rejects the API key.
        EmbeddingRateLimitError: If OpenAI rate-limits the request.
        EmbeddingConnectionError: If a network or timeout error occurs.
        EmbeddingServiceError: For other API or vector-count integrity failures.
    """
    validated_docs = _validate_documents(documents)
    active_model = embeddings_model or get_embeddings_model(model=model, settings=settings)

    model_name = (
        getattr(active_model, "model", None)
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
            resolved_vectors[key] = []  # sentinel to deduplicate within this batch
            keys_to_embed.append(key)
            texts_to_embed.append(doc.page_content)

    if texts_to_embed:
        new_vectors = _call_embeddings_api(active_model, texts_to_embed)
        for key, vector in zip(keys_to_embed, new_vectors, strict=True):
            vector_list = list(vector)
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
