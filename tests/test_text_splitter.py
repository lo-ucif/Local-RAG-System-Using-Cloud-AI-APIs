"""Tests for Phase 04 — Text Splitting (Document Chunking) service."""

from pathlib import Path

import pytest
from langchain_core.documents import Document

from app.core.config import get_settings
from app.services.document_loader import load_document, load_documents_from_directory
from app.services.text_splitter import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    InvalidDocumentInputError,
    InvalidSplitterConfigError,
    create_text_splitter,
    split_documents,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def _build_long_text_file(tmp_path: Path) -> Path:
    """Create a realistic multi-paragraph TXT document long enough for 4+ chunks."""
    paragraphs = [
        (
            f"Paragraph {i}: Retrieval-Augmented Generation (RAG) grounds cloud LLM responses "
            "in external knowledge retrieved from user documents. Splitting documents into "
            "coherent, overlapping chunks improves semantic retrieval accuracy while respecting "
            "model context limits and preserving source traceability for citations."
        )
        for i in range(1, 16)
    ]
    file_path = tmp_path / "long_rag_guide.txt"
    file_path.write_text("\n\n".join(paragraphs), encoding="utf-8")
    return file_path


def test_default_chunk_config_matches_spec() -> None:
    settings = get_settings()
    assert settings.chunk_size == DEFAULT_CHUNK_SIZE == 1000
    assert settings.chunk_overlap == DEFAULT_CHUNK_OVERLAP == 200

    splitter = create_text_splitter()
    assert splitter._chunk_size == 1000
    assert splitter._chunk_overlap == 200


def test_load_split_display_and_verify_metadata(tmp_path: Path) -> None:
    # 1. Load document using the existing document loader
    sample_file = _build_long_text_file(tmp_path)
    loaded_docs = load_document(sample_file)
    assert len(loaded_docs) == 1

    # 2. Split into chunks using default settings (chunk_size=1000, chunk_overlap=200)
    chunks = split_documents(loaded_docs)

    # 3. Print total number of chunks
    print(f"\nTotal chunks created: {len(chunks)}")
    assert len(chunks) >= 4
    assert all(isinstance(chunk, Document) for chunk in chunks)
    assert all(len(chunk.page_content) <= 1000 for chunk in chunks)

    # 4. Display the first three chunks
    for idx, chunk in enumerate(chunks[:3], start=1):
        print(f"\n--- Chunk {idx} (len={len(chunk.page_content)}) ---")
        print(f"Metadata: {chunk.metadata}")
        print(chunk.page_content)

    # 5. Verify original metadata is preserved on every chunk
    original_meta = loaded_docs[0].metadata
    for expected_idx, chunk in enumerate(chunks):
        for key, value in original_meta.items():
            assert chunk.metadata[key] == value
        assert chunk.metadata["chunk_index"] == expected_idx
        assert "start_index" in chunk.metadata


def test_split_loaded_fixture_directory_preserves_pdf_page_metadata() -> None:
    docs = load_documents_from_directory(FIXTURES_DIR)
    chunks = split_documents(docs)

    assert len(chunks) >= len(docs)
    pdf_chunks = [c for c in chunks if c.metadata["file_type"] == "pdf"]
    assert {c.metadata["page"] for c in pdf_chunks} == {0, 1}
    assert all(c.metadata["filename"] == "sample.pdf" for c in pdf_chunks)


def test_split_documents_supports_custom_overlap() -> None:
    long_doc = Document(
        page_content=" ".join(f"word{i}" for i in range(120)),
        metadata={"filename": "overlap.txt", "source": "/tmp/overlap.txt"},
    )
    chunks = split_documents([long_doc], chunk_size=120, chunk_overlap=30)

    assert len(chunks) >= 3
    assert all(len(c.page_content) <= 120 for c in chunks)
    # Verify consecutive chunks share overlapping text
    overlap_words = set(chunks[0].page_content.split()) & set(chunks[1].page_content.split())
    assert len(overlap_words) > 0


def test_original_document_metadata_is_not_mutated() -> None:
    original = Document(
        page_content="Some content to split cleanly.",
        metadata={"filename": "immutable.txt"},
    )
    chunks = split_documents([original], chunk_size=100, chunk_overlap=20)

    assert "chunk_index" in chunks[0].metadata
    assert "chunk_index" not in original.metadata
    assert "start_index" not in original.metadata


def test_empty_inputs_and_blank_documents() -> None:
    with pytest.raises(InvalidDocumentInputError):
        split_documents([])

    assert split_documents([], raise_on_empty=False) == []

    blank_docs = [Document(page_content="   \n\t  ", metadata={"filename": "blank.txt"})]
    with pytest.raises(InvalidDocumentInputError):
        split_documents(blank_docs)

    assert split_documents(blank_docs, raise_on_empty=False) == []

    mixed = [
        Document(page_content="  ", metadata={"filename": "blank.txt"}),
        Document(page_content="Valid text.", metadata={"filename": "valid.txt"}),
    ]
    chunks = split_documents(mixed)
    assert len(chunks) == 1
    assert chunks[0].metadata["filename"] == "valid.txt"


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [
        (0, 0),
        (-10, 0),
        (100, -1),
        (100, 100),
        (100, 150),
        (True, 0),
        (100, False),
    ],
)
def test_invalid_chunk_config_raises_error(chunk_size: object, chunk_overlap: object) -> None:
    doc = Document(page_content="Hello world.", metadata={})
    with pytest.raises(InvalidSplitterConfigError):
        split_documents(
            [doc],
            chunk_size=chunk_size,  # type: ignore[arg-type]
            chunk_overlap=chunk_overlap,  # type: ignore[arg-type]
        )


def test_empty_separators_raises_error() -> None:
    with pytest.raises(InvalidSplitterConfigError):
        create_text_splitter(separators=[])


def test_invalid_document_inputs_raise_error() -> None:
    with pytest.raises(InvalidDocumentInputError):
        split_documents("raw string instead of list")  # type: ignore[arg-type]

    with pytest.raises(InvalidDocumentInputError):
        split_documents(["not a Document object"])  # type: ignore[list-item]
