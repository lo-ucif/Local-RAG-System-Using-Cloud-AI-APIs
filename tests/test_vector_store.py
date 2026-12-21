"""Tests for Phase 06 — Persistent ChromaDB Vector Store service."""

from __future__ import annotations

import hashlib
from pathlib import Path
from unittest.mock import patch

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.core.config import PROJECT_ROOT, Settings
from app.services.document_loader import load_documents_from_directory
from app.services.text_splitter import split_documents
from app.services.vector_store import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_PERSIST_DIR,
    InvalidVectorStoreInputError,
    add_documents_to_vector_store,
    generate_chunk_id,
    get_collection_count,
    get_vector_store,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"
VECTOR_DIM = 32


class FakeEmbeddings(Embeddings):
    """Deterministic offline stand-in for the Phase 05 OpenAI embeddings model."""

    def __init__(self, dim: int = VECTOR_DIM) -> None:
        self.dim = dim
        self.embed_calls: list[list[str]] = []

    def _embed(self, text: str) -> list[float]:
        seed = hashlib.sha256(text.encode()).digest()
        return [seed[i % len(seed)] / 255.0 for i in range(self.dim)]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.embed_calls.append(list(texts))
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def _fresh_settings(
    *,
    chroma_dir: str = DEFAULT_PERSIST_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        CHROMA_PERSIST_DIR=chroma_dir,
        CHROMA_COLLECTION_NAME=collection_name,
    )


def test_default_vector_store_settings_match_spec() -> None:
    cfg = _fresh_settings()
    assert cfg.chroma_collection_name == "rag_documents"
    assert cfg.chroma_persist_dir == "chroma_db"
    assert (PROJECT_ROOT / cfg.chroma_persist_dir).name == "chroma_db"


def test_get_vector_store_reuses_phase_05_embedding_model(tmp_path: Path) -> None:
    cfg = _fresh_settings(chroma_dir=str(tmp_path / "chroma_db"))
    fake_embeddings = FakeEmbeddings()
    with patch(
        "app.services.vector_store.get_embeddings_model",
        return_value=fake_embeddings,
    ) as mock_get:
        store = get_vector_store(settings=cfg)
        assert store._embedding_function is fake_embeddings
        mock_get.assert_called_once()


def test_end_to_end_load_split_store_persist_and_prevent_duplicates(tmp_path: Path) -> None:
    persist_dir = tmp_path / "chroma_db"
    embeddings = FakeEmbeddings()

    # 1. Load documents using the existing Phase 03 loader
    loaded_docs = load_documents_from_directory(FIXTURES_DIR)
    assert len(loaded_docs) == 4

    # 2. Split documents using the existing Phase 04 text splitter
    chunks = split_documents(loaded_docs)
    assert len(chunks) >= 4

    # 3. Initialize persistent ChromaDB collection
    store = get_vector_store(
        collection_name="rag_documents",
        persist_directory=persist_dir,
        embedding_function=embeddings,
    )
    assert store._collection.name == "rag_documents"
    assert persist_dir.is_dir()

    # 4. Store document chunks (first run)
    first_result = add_documents_to_vector_store(chunks, vector_store=store)
    assert len(first_result.added_ids) == len(chunks)
    assert first_result.skipped_ids == []
    assert len(embeddings.embed_calls) == 1

    # 5. Check the collection count
    count_after_first = get_collection_count(store)
    assert count_after_first == len(chunks)
    assert first_result.total_count == len(chunks)

    # 6. Verify that metadata is preserved in ChromaDB
    stored = store.get(include=["documents", "metadatas"])
    assert len(stored["ids"]) == len(chunks)
    stored_filenames = {meta["filename"] for meta in stored["metadatas"]}
    assert stored_filenames == {"sample.pdf", "sample.docx", "sample.txt"}
    pdf_pages = {
        meta["page"] for meta in stored["metadatas"] if meta.get("file_type") == "pdf"
    }
    assert pdf_pages == {0, 1}
    assert all("source" in meta and "chunk_index" in meta for meta in stored["metadatas"])

    # 7. Re-open ChromaDB from disk and run ingestion a second time
    reopened_store = get_vector_store(
        collection_name="rag_documents",
        persist_directory=persist_dir,
        embedding_function=embeddings,
    )
    second_result = add_documents_to_vector_store(chunks, vector_store=reopened_store)

    assert second_result.added_ids == []
    assert len(second_result.skipped_ids) == len(chunks)
    assert second_result.total_count == count_after_first
    assert get_collection_count(reopened_store) == count_after_first
    # Second run must NOT trigger any redundant embedding calls
    assert len(embeddings.embed_calls) == 1

    print(f"\nCollection count after 1st run: {count_after_first}")
    print(f"Added on 2nd run: {len(second_result.added_ids)}")
    print(f"Skipped duplicates on 2nd run: {len(second_result.skipped_ids)}")
    print(f"Collection count after 2nd run: {second_result.total_count}")


def test_generate_chunk_id_is_deterministic_and_unique() -> None:
    doc_a = Document(
        page_content="Shared sentence.",
        metadata={"file_path": "/docs/a.txt", "page": 0, "chunk_index": 0},
    )
    doc_a_copy = Document(
        page_content="Shared sentence.",
        metadata={"file_path": "/docs/a.txt", "page": 0, "chunk_index": 0},
    )
    doc_b = Document(
        page_content="Shared sentence.",
        metadata={"file_path": "/docs/b.txt", "page": 0, "chunk_index": 0},
    )
    assert generate_chunk_id(doc_a) == generate_chunk_id(doc_a_copy)
    assert generate_chunk_id(doc_a) != generate_chunk_id(doc_b)


def test_deduplicates_identical_chunks_within_single_batch(tmp_path: Path) -> None:
    store = get_vector_store(
        persist_directory=tmp_path / "batch_chroma",
        embedding_function=FakeEmbeddings(),
    )
    duplicate_chunk = Document(
        page_content="Duplicate chunk in same batch.",
        metadata={"file_path": "/docs/dup.txt", "chunk_index": 0},
    )
    unique_chunk = Document(
        page_content="Unique chunk in same batch.",
        metadata={"file_path": "/docs/dup.txt", "chunk_index": 1},
    )

    result = add_documents_to_vector_store(
        [duplicate_chunk, unique_chunk, duplicate_chunk],
        vector_store=store,
    )
    assert len(result.added_ids) == 2
    assert len(result.skipped_ids) == 1
    assert result.total_count == 2


def test_metadata_sanitization_handles_non_scalar_values(tmp_path: Path) -> None:
    store = get_vector_store(
        persist_directory=tmp_path / "meta_chroma",
        embedding_function=FakeEmbeddings(),
    )
    original_meta = {
        "filename": "notes.txt",
        "path_obj": Path("data/documents/notes.txt"),
        "tags": ["rag", "chroma"],
    }
    doc = Document(page_content="Metadata sanitization test.", metadata=original_meta)

    result = add_documents_to_vector_store([doc], vector_store=store)
    stored_meta = store.get(ids=result.added_ids, include=["metadatas"])["metadatas"][0]

    assert stored_meta["filename"] == "notes.txt"
    assert stored_meta["path_obj"] == str(Path("data/documents/notes.txt"))
    assert stored_meta["tags"] == '["rag", "chroma"]'
    # Original metadata dict must not be mutated
    assert isinstance(original_meta["path_obj"], Path)
    assert isinstance(original_meta["tags"], list)


def test_invalid_inputs_raise_error(tmp_path: Path) -> None:
    embeddings = FakeEmbeddings()
    store = get_vector_store(
        persist_directory=tmp_path / "invalid_chroma",
        embedding_function=embeddings,
    )

    with pytest.raises(InvalidVectorStoreInputError):
        add_documents_to_vector_store([], vector_store=store)

    with pytest.raises(InvalidVectorStoreInputError):
        add_documents_to_vector_store("raw string", vector_store=store)  # type: ignore[arg-type]

    with pytest.raises(InvalidVectorStoreInputError):
        add_documents_to_vector_store(["not a Document"], vector_store=store)  # type: ignore[list-item]

    with pytest.raises(InvalidVectorStoreInputError):
        add_documents_to_vector_store([Document(page_content="   ")], vector_store=store)

    with pytest.raises(InvalidVectorStoreInputError):
        get_vector_store(collection_name="   ", embedding_function=embeddings)

    with pytest.raises(InvalidVectorStoreInputError):
        get_vector_store(persist_directory="   ", embedding_function=embeddings)
