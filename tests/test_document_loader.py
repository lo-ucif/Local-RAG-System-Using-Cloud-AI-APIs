"""Tests for Phase 03 — Document Loading service."""

from pathlib import Path

import pytest
from docx import Document as DocxFile
from langchain_core.documents import Document

from app.core.config import PROJECT_ROOT
from app.services.document_loader import (
    CorruptedDocumentError,
    DocumentNotFoundError,
    EmptyDocumentError,
    UnsupportedFileTypeError,
    get_default_documents_dir,
    load_document,
    load_documents_from_directory,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"
SAMPLE_PDF = FIXTURES_DIR / "sample.pdf"
SAMPLE_DOCX = FIXTURES_DIR / "sample.docx"
SAMPLE_TXT = FIXTURES_DIR / "sample.txt"


def test_load_pdf_extracts_pages_and_metadata() -> None:
    docs = load_document(SAMPLE_PDF)

    assert len(docs) == 2
    assert all(isinstance(doc, Document) for doc in docs)

    assert "Page one: PDF document loading with PyPDFLoader." in docs[0].page_content
    assert "Page two: Preserving page metadata in LangChain Documents." in docs[1].page_content

    for expected_page, doc in enumerate(docs):
        assert doc.metadata["filename"] == "sample.pdf"
        assert doc.metadata["file_path"] == str(SAMPLE_PDF.resolve())
        assert doc.metadata["source"] == str(SAMPLE_PDF.resolve())
        assert doc.metadata["file_type"] == "pdf"
        assert doc.metadata["page"] == expected_page


def test_load_docx_extracts_paragraphs_tables_and_metadata() -> None:
    docs = load_document(SAMPLE_DOCX)

    assert len(docs) == 1
    doc = docs[0]
    assert isinstance(doc, Document)
    assert "Phase 03 RAG Guide" in doc.page_content
    assert "paragraph extraction using python-docx" in doc.page_content
    assert "Component | Status" in doc.page_content
    assert "Document Loader | Ready" in doc.page_content

    assert doc.metadata["filename"] == "sample.docx"
    assert doc.metadata["file_path"] == str(SAMPLE_DOCX.resolve())
    assert doc.metadata["source"] == str(SAMPLE_DOCX.resolve())
    assert doc.metadata["file_type"] == "docx"


def test_load_txt_extracts_content_and_metadata() -> None:
    docs = load_document(SAMPLE_TXT)

    assert len(docs) == 1
    doc = docs[0]
    assert isinstance(doc, Document)
    assert "Retrieval-Augmented Generation (RAG)" in doc.page_content
    assert "Phase 03 document loading" in doc.page_content

    assert doc.metadata["filename"] == "sample.txt"
    assert doc.metadata["file_path"] == str(SAMPLE_TXT.resolve())
    assert doc.metadata["source"] == str(SAMPLE_TXT.resolve())
    assert doc.metadata["file_type"] == "txt"


def test_extension_matching_is_case_insensitive(tmp_path: Path) -> None:
    upper_txt = tmp_path / "NOTES.TXT"
    upper_txt.write_text("Uppercase extension test.", encoding="utf-8")

    docs = load_document(upper_txt)

    assert len(docs) == 1
    assert docs[0].metadata["filename"] == "NOTES.TXT"
    assert docs[0].metadata["file_type"] == "txt"


def test_missing_file_raises_not_found(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.pdf"
    with pytest.raises(DocumentNotFoundError):
        load_document(missing)


def test_directory_path_passed_to_load_document_raises_not_found(tmp_path: Path) -> None:
    with pytest.raises(DocumentNotFoundError):
        load_document(tmp_path)


@pytest.mark.parametrize("filename", ["report.csv", "archive.zip", "README", "notes.md"])
def test_unsupported_extension_raises_error(tmp_path: Path, filename: str) -> None:
    bad_file = tmp_path / filename
    bad_file.write_text("some content", encoding="utf-8")

    with pytest.raises(UnsupportedFileTypeError):
        load_document(bad_file)


@pytest.mark.parametrize("filename", ["empty.txt", "empty.pdf", "empty.docx"])
def test_zero_byte_file_raises_empty_document_error(tmp_path: Path, filename: str) -> None:
    empty_file = tmp_path / filename
    empty_file.write_bytes(b"")

    with pytest.raises(EmptyDocumentError):
        load_document(empty_file)


def test_whitespace_only_txt_raises_empty_document_error(tmp_path: Path) -> None:
    blank = tmp_path / "blank.txt"
    blank.write_text("   \n\t\r\n  ", encoding="utf-8")

    with pytest.raises(EmptyDocumentError):
        load_document(blank)


def test_empty_docx_raises_empty_document_error(tmp_path: Path) -> None:
    blank_docx = tmp_path / "blank.docx"
    DocxFile().save(blank_docx)

    with pytest.raises(EmptyDocumentError):
        load_document(blank_docx)


def test_corrupted_pdf_raises_corrupted_document_error(tmp_path: Path) -> None:
    bad_pdf = tmp_path / "corrupt.pdf"
    bad_pdf.write_bytes(b"%PDF-1.4\nnot a valid pdf structure")

    with pytest.raises(CorruptedDocumentError):
        load_document(bad_pdf)


def test_corrupted_docx_raises_corrupted_document_error(tmp_path: Path) -> None:
    bad_docx = tmp_path / "corrupt.docx"
    bad_docx.write_bytes(b"not a zip archive at all")

    with pytest.raises(CorruptedDocumentError):
        load_document(bad_docx)


def test_corrupted_txt_raises_corrupted_document_error(tmp_path: Path) -> None:
    bad_txt = tmp_path / "corrupt.txt"
    bad_txt.write_bytes(b"\x80\x81\x82\xff\xfe\xfd\x00\x00")

    with pytest.raises(CorruptedDocumentError):
        load_document(bad_txt)


def test_load_documents_from_directory_loads_all_supported_and_ignores_others() -> None:
    docs = load_documents_from_directory(FIXTURES_DIR)

    # 1 docx + 2 pdf pages + 1 txt = 4 documents
    assert len(docs) == 4
    filenames = {doc.metadata["filename"] for doc in docs}
    assert filenames == {"sample.pdf", "sample.docx", "sample.txt"}


def test_load_documents_from_directory_recursive_option(tmp_path: Path) -> None:
    (tmp_path / "root.txt").write_text("root doc", encoding="utf-8")
    (tmp_path / ".gitkeep").write_text("", encoding="utf-8")
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "child.txt").write_text("child doc", encoding="utf-8")

    non_recursive = load_documents_from_directory(tmp_path, recursive=False)
    assert [d.metadata["filename"] for d in non_recursive] == ["root.txt"]

    recursive = load_documents_from_directory(tmp_path, recursive=True)
    assert [d.metadata["filename"] for d in recursive] == ["child.txt", "root.txt"]


def test_load_documents_from_directory_skip_errors(tmp_path: Path) -> None:
    (tmp_path / "valid.txt").write_text("Valid content.", encoding="utf-8")
    (tmp_path / "empty.txt").write_text("   ", encoding="utf-8")
    (tmp_path / "broken.pdf").write_bytes(b"corrupted pdf bytes")

    with pytest.raises(CorruptedDocumentError):
        load_documents_from_directory(tmp_path, skip_errors=False)

    docs = load_documents_from_directory(tmp_path, skip_errors=True)
    assert len(docs) == 1
    assert docs[0].metadata["filename"] == "valid.txt"


def test_load_documents_from_missing_directory_raises_not_found(tmp_path: Path) -> None:
    with pytest.raises(DocumentNotFoundError):
        load_documents_from_directory(tmp_path / "nonexistent")


def test_default_documents_dir_points_to_data_documents() -> None:
    default_dir = get_default_documents_dir()
    assert default_dir == PROJECT_ROOT / "data" / "documents"
    assert default_dir.is_dir()
    assert load_documents_from_directory() == []
