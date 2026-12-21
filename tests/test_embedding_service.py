"""Tests for Phase 05 — HuggingFace Embeddings service."""

from __future__ import annotations

import hashlib
from pathlib import Path
from unittest.mock import patch

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.core.config import Settings, get_settings
from app.services.document_loader import load_document
from app.services.embedding_service import (
    DEFAULT_EMBEDDING_DIMENSION,
    DEFAULT_EMBEDDING_MODEL,
    EmbeddedDocument,
    EmbeddingInitializationError,
    EmbeddingServiceError,
    InvalidEmbeddingInputError,
    clear_embeddings_cache,
    generate_embeddings,
    get_embeddings_model,
)
from app.services.text_splitter import split_documents


class FakeEmbeddings(Embeddings):
    """Deterministic offline stand-in matching 384-dim MiniLM vectors."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        dim: int = DEFAULT_EMBEDDING_DIMENSION,
    ) -> None:
        self.model_name = model_name
        self.dim = dim
        self.calls: list[list[str]] = []

    def _vector_for(self, text: str) -> list[float]:
        seed = hashlib.sha256(text.encode()).digest()
        return [seed[i % len(seed)] / 255.0 for i in range(self.dim)]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [self._vector_for(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector_for(text)


def _build_long_text_file(tmp_path: Path) -> Path:
    paragraphs = [
        (
            f"Section {i}: RAG pipelines convert chunked documents into dense "
            "numerical vectors using HuggingFace embedding models while preserving metadata."
        )
        for i in range(1, 14)
    ]
    file_path = tmp_path / "rag_embeddings_sample.txt"
    file_path.write_text("\n\n".join(paragraphs), encoding="utf-8")
    return file_path


def test_default_embedding_model_configuration() -> None:
    settings = get_settings()
    assert settings.embedding_model == DEFAULT_EMBEDDING_MODEL
    assert settings.embedding_model == "sentence-transformers/all-MiniLM-L6-v2"
    assert DEFAULT_EMBEDDING_DIMENSION == 384


def test_get_embeddings_model_initializes_without_openai_key_and_caches() -> None:
    clear_embeddings_cache()
    cfg = Settings(_env_file=None)  # type: ignore[call-arg]
    fake_hf = FakeEmbeddings()

    with patch("app.services.embedding_service.HuggingFaceEmbeddings", return_value=fake_hf) as mock_cls:
        first = get_embeddings_model(settings=cfg)
        second = get_embeddings_model(settings=cfg)

    assert first is second
    mock_cls.assert_called_once_with(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        encode_kwargs={"normalize_embeddings": True},
    )
    clear_embeddings_cache()


def test_get_embeddings_model_wraps_init_failure() -> None:
    clear_embeddings_cache()
    cfg = Settings(_env_file=None)  # type: ignore[call-arg]

    with (
        patch(
            "app.services.embedding_service.HuggingFaceEmbeddings",
            side_effect=RuntimeError("model download failed"),
        ),
        pytest.raises(EmbeddingInitializationError, match="model download failed"),
    ):
        get_embeddings_model(settings=cfg)
    clear_embeddings_cache()


def test_get_embeddings_model_blank_model_name_raises_error() -> None:
    cfg = Settings(_env_file=None)  # type: ignore[call-arg]
    with pytest.raises(InvalidEmbeddingInputError):
        get_embeddings_model(model="   ", settings=cfg)


def test_end_to_end_load_split_and_embed_chunks(tmp_path: Path) -> None:
    sample_file = _build_long_text_file(tmp_path)
    loaded_docs = load_document(sample_file)
    chunks = split_documents(loaded_docs)
    assert len(chunks) >= 2

    fake_model = FakeEmbeddings()
    embedded_docs = generate_embeddings(chunks, embeddings_model=fake_model)

    assert len(embedded_docs) == len(chunks)
    assert len(embedded_docs[0].vector) == DEFAULT_EMBEDDING_DIMENSION
    for chunk, embedded in zip(chunks, embedded_docs, strict=True):
        assert isinstance(embedded, EmbeddedDocument)
        assert embedded.content == chunk.page_content
        assert embedded.metadata == chunk.metadata
        assert len(embedded.vector) == DEFAULT_EMBEDDING_DIMENSION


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
    assert len(fake_model.calls) == 1
    assert fake_model.calls[0] == ["Repeated chunk text.", "Unique chunk text."]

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


def test_vector_count_mismatch_raises_service_error() -> None:
    class BadCountEmbeddings(Embeddings):
        model_name = DEFAULT_EMBEDDING_MODEL

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return []

        def embed_query(self, text: str) -> list[float]:
            return []

    with pytest.raises(EmbeddingServiceError, match="mismatch"):
        generate_embeddings([Document(page_content="One chunk")], embeddings_model=BadCountEmbeddings())
