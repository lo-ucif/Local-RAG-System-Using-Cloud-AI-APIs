"""Document loading service built on LangChain document loaders.

Supports PDF (.pdf), DOCX (.docx), and plain-text (.txt) files while preserving
and normalizing document metadata. Intended strictly for raw document loading;
chunking, embeddings, and vector storage belong to later phases.
"""

from __future__ import annotations

import logging
import zipfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from docx import Document as DocxFile
from docx.opc.exceptions import PackageNotFoundError
from docx.table import Table
from docx.text.paragraph import Paragraph
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document
from pypdf.errors import EmptyFileError, PdfReadError, PdfStreamError

from app.core.config import PROJECT_ROOT, get_settings

logger = logging.getLogger(__name__)

LoaderFactory = Callable[[Path], BaseLoader]


class DocumentLoaderError(Exception):
    """Base exception for document loading failures."""


class DocumentNotFoundError(DocumentLoaderError):
    """Raised when a target document file or directory does not exist."""


class UnsupportedFileTypeError(DocumentLoaderError):
    """Raised when a file extension is not supported."""


class EmptyDocumentError(DocumentLoaderError):
    """Raised when a document contains no extractable text."""


class CorruptedDocumentError(DocumentLoaderError):
    """Raised when a document cannot be parsed due to invalid or corrupted data."""


class DocxLoader(BaseLoader):
    """LangChain-compatible loader for `.docx` files backed by `python-docx`.

    Extracts paragraphs and tables in document reading order and yields a single
    `Document` representing the file.
    """

    def __init__(self, file_path: str | Path) -> None:
        self.file_path = Path(file_path)

    def lazy_load(self) -> Iterator[Document]:
        try:
            docx_file = DocxFile(str(self.file_path))
        except (PackageNotFoundError, zipfile.BadZipFile, KeyError, ValueError, OSError) as exc:
            raise CorruptedDocumentError(
                f"Failed to open DOCX file '{self.file_path.name}': {exc}"
            ) from exc

        blocks: list[str] = []
        for item in docx_file.iter_inner_content():
            if isinstance(item, Paragraph):
                text = item.text.strip()
                if text:
                    blocks.append(text)
            elif isinstance(item, Table):
                for row in item.rows:
                    cells = [cell.text.strip() for cell in row.cells]
                    if any(cells):
                        blocks.append(" | ".join(cells))

        yield Document(
            page_content="\n\n".join(blocks),
            metadata={"source": str(self.file_path)},
        )


def _build_pdf_loader(file_path: Path) -> BaseLoader:
    return PyPDFLoader(str(file_path), mode="page")


def _build_docx_loader(file_path: Path) -> BaseLoader:
    return DocxLoader(file_path)


def _build_text_loader(file_path: Path) -> BaseLoader:
    return TextLoader(str(file_path), encoding="utf-8", autodetect_encoding=False)


LOADER_REGISTRY: dict[str, LoaderFactory] = {
    ".pdf": _build_pdf_loader,
    ".docx": _build_docx_loader,
    ".txt": _build_text_loader,
}

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(LOADER_REGISTRY.keys())


def get_default_documents_dir() -> Path:
    """Resolve the configured documents directory (defaults to `data/documents/`)."""
    configured = Path(get_settings().documents_dir)
    if configured.is_absolute():
        return configured
    return PROJECT_ROOT / configured


def _validate_file_path(file_path: str | Path) -> Path:
    path = Path(file_path).expanduser().resolve()
    if not path.exists():
        raise DocumentNotFoundError(f"Document file not found: '{path}'.")
    if not path.is_file():
        raise DocumentNotFoundError(f"Path is not a file: '{path}'.")

    extension = path.suffix.lower()
    if extension not in LOADER_REGISTRY:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise UnsupportedFileTypeError(
            f"Unsupported file extension '{extension or '<none>'}' for '{path.name}'. "
            f"Supported extensions: {supported}."
        )
    return path


def _enrich_metadata(doc: Document, path: Path) -> Document:
    """Preserve loader metadata and attach normalized file metadata fields."""
    metadata: dict[str, Any] = dict(doc.metadata) if doc.metadata else {}
    metadata["source"] = str(path)
    metadata["filename"] = path.name
    metadata["file_path"] = str(path)
    metadata["file_type"] = path.suffix.lower().lstrip(".")
    # Preserve page number metadata when provided by the loader (e.g. PyPDFLoader).
    return Document(page_content=doc.page_content, metadata=metadata)


def load_document(file_path: str | Path) -> list[Document]:
    """Load a single supported document and return LangChain `Document` objects.

    Args:
        file_path: Path to a `.pdf`, `.docx`, or `.txt` file.

    Returns:
        List of non-empty LangChain `Document` objects with preserved metadata.

    Raises:
        DocumentNotFoundError: If the file does not exist or is not a regular file.
        UnsupportedFileTypeError: If the file extension is not supported.
        EmptyDocumentError: If the file is empty or contains only whitespace.
        CorruptedDocumentError: If the file is invalid, corrupted, or cannot be decoded.
        DocumentLoaderError: For any other unexpected loader failure.
    """
    path = _validate_file_path(file_path)

    if path.stat().st_size == 0:
        raise EmptyDocumentError(f"Document file is empty: '{path.name}'.")

    loader = LOADER_REGISTRY[path.suffix.lower()](path)

    try:
        raw_documents = loader.load()
    except DocumentLoaderError:
        raise
    except EmptyFileError as exc:
        raise EmptyDocumentError(f"Document file is empty: '{path.name}'.") from exc
    except (
        PdfReadError,
        PdfStreamError,
        PackageNotFoundError,
        zipfile.BadZipFile,
        UnicodeDecodeError,
        RuntimeError,
    ) as exc:
        raise CorruptedDocumentError(
            f"Invalid or corrupted document '{path.name}': {exc}"
        ) from exc
    except OSError as exc:
        raise DocumentLoaderError(
            f"I/O error while reading '{path.name}': {exc}"
        ) from exc
    except Exception as exc:
        raise DocumentLoaderError(
            f"Unexpected error while loading '{path.name}': {exc}"
        ) from exc

    documents = [
        _enrich_metadata(doc, path)
        for doc in raw_documents
        if doc.page_content and doc.page_content.strip()
    ]

    if not documents:
        raise EmptyDocumentError(
            f"No extractable text content found in '{path.name}'."
        )

    return documents


def load_documents_from_directory(
    directory_path: str | Path | None = None,
    *,
    recursive: bool = False,
    skip_errors: bool = False,
) -> list[Document]:
    """Load all supported documents from a directory.

    Args:
        directory_path: Directory to scan. Defaults to the configured
            `DOCUMENTS_DIR` (`data/documents/`).
        recursive: Whether to scan nested subdirectories.
        skip_errors: If `True`, log and skip files that fail to load instead of
            raising. Defaults to `False` (fail fast).

    Returns:
        Combined list of LangChain `Document` objects in deterministic path order.

    Raises:
        DocumentNotFoundError: If the target directory does not exist or is not a directory.
        DocumentLoaderError: If any file fails to load while `skip_errors=False`.
    """
    target_dir = (
        Path(directory_path).expanduser().resolve()
        if directory_path is not None
        else get_default_documents_dir().resolve()
    )

    if not target_dir.exists():
        raise DocumentNotFoundError(f"Documents directory not found: '{target_dir}'.")
    if not target_dir.is_dir():
        raise DocumentNotFoundError(f"Path is not a directory: '{target_dir}'.")

    pattern = "**/*" if recursive else "*"
    candidate_files = sorted(
        p
        for p in target_dir.glob(pattern)
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    loaded_documents: list[Document] = []
    for file_path in candidate_files:
        try:
            loaded_documents.extend(load_document(file_path))
        except DocumentLoaderError as exc:
            if not skip_errors:
                raise
            logger.warning("Skipping document '%s': %s", file_path.name, exc)

    return loaded_documents
