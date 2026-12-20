"""Tests for Phase 05 — Embeddings service."""

from __future__ import annotations

import hashlib
from pathlib import Path

import httpx
import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
from openai import APIConnectionError, AuthenticationError, RateLimitError
from pydantic import SecretStr

from app.core.config import Settings, get_settings
from app.services.document_loader import load_document
from app.services.embedding_service import (
    DEFAULT_EMBEDDING_MODEL,
    EmbeddedDocument,
    EmbeddingConnectionError,
    EmbeddingRateLimitError,
    EmbeddingServiceError,
    InvalidEmbeddingAPIKeyError,
    InvalidEmbeddingInputError,
    MissingEmbeddingAPIKeyError,
    clear_embeddings_cache,
    generate_embeddings,
    get_embeddings_model,
)
from app.services.text_splitter import split_documents

FIXTURES_DIR = Path(__file__).parent / "fixtures"
OPENAI_VECTOR_DIM = 1536


class FakeEmbeddings(Embeddings):
    """Deterministic offline stand-in for `OpenAIEmbeddings` matching 1536-dim vectors."""

    def __init__(self, model: str = DEFAULT_EMBEDDING_MODEL, dim: int = OPENAI_VECTOR_DIM) -> None:
        self.model = model
        self.dim = dim
        self.calls: list[list[str]] = []

    def _vector_for(self, text: str) -> list[float]:
        seed = hashlib.sha256(text.encode("utf-8")).digest()
        return [seed[i % len(seed)] / 255.0 for i in range(self.dim)]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [self._vector_for(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector_for(text)


class FailingEmbeddings(Embeddings):
    """Fake embeddings client that raises a preconfigured exception."""

    def __init__(self, error: Exception) -> None:
        self.model = DEFAULT_EMBEDDING_MODEL
        self._error = error

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise self._error

    def embed_query(self, text: str) -> list[float]:
        raise self._error


def _build_settings(openai_key: str | None) -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        OPENAI_API_KEY=SecretStr(openai_key) if openai_key is not None else None,
    )


def _build_long_text_file(tmp_path: Path) -> Path:
    paragraphs = [
        (
            f"Section {i}: Cloud-based RAG pipelines convert chunked documents into dense "
            "numerical vectors using OpenAI embedding models while preserving source metadata."
        )
        for i in range(1, 14)
    ]
    file_path = tmp_path / "rag_embeddings_sample.txt"
    file_path.write_text("\n\n".join(paragraphs), encoding="utf-8")
    return file_path


def test_default_embedding_model_configuration() -> None:
    settings = get_settings()
    assert settings.embedding_model == DEFAULT_EMBEDDING_MODEL == "text-embedding-3-small"


def test_get_embeddings_model_uses_default_model_and_caches_instance() -> None:
    clear_embeddings_cache()
    cfg = _build_settings("test-key-value")

    first = get_embeddings_model(settings=cfg)
    second = get_embeddings_model(settings=cfg)

    assert isinstance(first, OpenAIEmbeddings)
    assert first.model == "text-embedding-3-small"
    assert first is second
    clear_embeddings_cache()


def test_get_embeddings_model_missing_key_raises_error() -> None:
    cfg = _build_settings(None)
    with pytest.raises(MissingEmbeddingAPIKeyError):
        get_embeddings_model(settings=cfg)


def test_get_embeddings_model_blank_model_name_raises_error() -> None:
    cfg = _build_settings("test-key-value")
    with pytest.raises(InvalidEmbeddingInputError):
        get_embeddings_model(model="   ", settings=cfg)


def test_end_to_end_load_split_and_embed_chunks(tmp_path: Path) -> None:
    # 1. Load documents using the existing loader
    sample_file = _build_long_text_file(tmp_path)
    loaded_docs = load_document(sample_file)

    # 2. Split documents using the existing text splitter
    chunks = split_documents(loaded_docs)
    assert len(chunks) >= 2

    # 3. Generate embeddings for the resulting chunks
    fake_model = FakeEmbeddings()
    embedded_docs = generate_embeddings(chunks, embeddings_model=fake_model)

    # 4. Display total number of vectors
    print(f"\nTotal vectors generated: {len(embedded_docs)}")

    # 5. Display dimensions of the first vector
    first_vector_dim = len(embedded_docs[0].vector)
    print(f"First vector dimensions: {first_vector_dim}")

    # 6. Verify vector count matches chunk count and metadata is preserved
    assert len(embedded_docs) == len(chunks)
    assert first_vector_dim == OPENAI_VECTOR_DIM

    for chunk, embedded in zip(chunks, embedded_docs, strict=True):
        assert isinstance(embedded, EmbeddedDocument)
        assert embedded.content == chunk.page_content
        assert embedded.metadata == chunk.metadata
        assert len(embedded.vector) == OPENAI_VECTOR_DIM
        assert all(isinstance(v, float) for v in embedded.vector)


def test_metadata_copy_prevents_mutation_of_original_document() -> None:
    doc = Document(page_content="Immutable metadata check.", metadata={"filename": "a.txt"})
    embedded = generate_embeddings([doc], embeddings_model=FakeEmbeddings())

    embedded[0].metadata["extra"] = "changed"
    assert "extra" not in doc.metadata


def test_deduplication_and_cache_avoid_repeated_embedding_calls() -> None:
    chunks = [
        Document(page_content="Repeated chunk text.", metadata={"chunk_index": 0}),
        Document(page_content="Unique chunk text.", metadata={"chunk_index": 1}),
        Document(page_content="Repeated chunk text.", metadata={"chunk_index": 2}),
    ]
    fake_model = FakeEmbeddings()
    cache: dict[str, list[float]] = {}

    first_run = generate_embeddings(chunks, embeddings_model=fake_model, cache=cache)
    assert len(first_run) == 3
    # Only the 2 unique texts should have been sent to the embeddings API
    assert len(fake_model.calls) == 1
    assert fake_model.calls[0] == ["Repeated chunk text.", "Unique chunk text."]
    assert first_run[0].vector == first_run[2].vector
    assert first_run[0].metadata["chunk_index"] == 0
    assert first_run[2].metadata["chunk_index"] == 2

    # Second run with the same cache should make ZERO additional API calls
    second_run = generate_embeddings(chunks, embeddings_model=fake_model, cache=cache)
    assert len(fake_model.calls) == 1
    assert [item.vector for item in second_run] == [item.vector for item in first_run]


def test_invalid_inputs_raise_error() -> None:
    fake_model = FakeEmbeddings()

    with pytest.raises(InvalidEmbeddingInputError):
        generate_embeddings([], embeddings_model=fake_model)

    with pytest.raises(InvalidEmbeddingInputError):
        generate_embeddings("raw string", embeddings_model=fake_model)  # type: ignore[arg-type]

    with pytest.raises(InvalidEmbeddingInputError):
        generate_embeddings(["not a Document"], embeddings_model=fake_model)  # type: ignore[list-item]

    with pytest.raises(InvalidEmbeddingInputError):
        generate_embeddings([Document(page_content="   ")], embeddings_model=fake_model)


def _mock_http_response(status_code: int) -> httpx.Response:
    request = httpx.Request("POST", "https://api.openai.com/v1/embeddings")
    return httpx.Response(status_code=status_code, request=request)


def test_openai_error_translation() -> None:
    doc = [Document(page_content="Trigger error handling.")]

    auth_err = AuthenticationError("invalid key", response=_mock_http_response(401), body=None)
    with pytest.raises(InvalidEmbeddingAPIKeyError):
        generate_embeddings(doc, embeddings_model=FailingEmbeddings(auth_err))

    rate_err = RateLimitError("rate limit", response=_mock_http_response(429), body=None)
    with pytest.raises(EmbeddingRateLimitError):
        generate_embeddings(doc, embeddings_model=FailingEmbeddings(rate_err))

    conn_err = APIConnectionError(request=_mock_http_response(503).request)
    with pytest.raises(EmbeddingConnectionError):
        generate_embeddings(doc, embeddings_model=FailingEmbeddings(conn_err))


def test_vector_count_mismatch_raises_service_error() -> None:
    class BadCountEmbeddings(Embeddings):
        model = DEFAULT_EMBEDDING_MODEL

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return []  # deliberately wrong length

        def embed_query(self, text: str) -> list[float]:
            return []

    docs = [Document(page_content="One chunk")]
    with pytest.raises(EmbeddingServiceError, match="mismatch"):
        generate_embeddings(docs, embeddings_model=BadCountEmbeddings())
