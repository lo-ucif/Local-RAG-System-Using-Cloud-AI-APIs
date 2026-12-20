"""Text splitting (document chunking) service built on LangChain.

Splits loaded LangChain `Document` objects into smaller, overlapping chunks
suitable for downstream embedding generation while preserving all original
document metadata.
"""

from __future__ import annotations

from collections.abc import Sequence

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import get_settings

DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200
DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ", "")


class TextSplitterError(Exception):
    """Base exception for text splitting failures."""


class InvalidSplitterConfigError(TextSplitterError):
    """Raised when splitter configuration values are invalid."""


class InvalidDocumentInputError(TextSplitterError):
    """Raised when input documents are missing, empty, or malformed."""


def _validate_positive_int(value: object, name: str, *, allow_zero: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidSplitterConfigError(
            f"{name} must be an integer, got {type(value).__name__}."
        )
    if allow_zero and value < 0:
        raise InvalidSplitterConfigError(f"{name} must be >= 0, got {value}.")
    if not allow_zero and value <= 0:
        raise InvalidSplitterConfigError(f"{name} must be > 0, got {value}.")
    return value


def _resolve_chunk_config(
    chunk_size: int | None,
    chunk_overlap: int | None,
) -> tuple[int, int]:
    settings = get_settings()
    resolved_size = (
        settings.chunk_size if chunk_size is None else chunk_size
    )
    resolved_overlap = (
        settings.chunk_overlap if chunk_overlap is None else chunk_overlap
    )

    resolved_size = _validate_positive_int(resolved_size, "chunk_size", allow_zero=False)
    resolved_overlap = _validate_positive_int(
        resolved_overlap, "chunk_overlap", allow_zero=True
    )

    if resolved_overlap >= resolved_size:
        raise InvalidSplitterConfigError(
            f"chunk_overlap ({resolved_overlap}) must be smaller than "
            f"chunk_size ({resolved_size})."
        )
    return resolved_size, resolved_overlap


def create_text_splitter(
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    *,
    separators: Sequence[str] | None = None,
    add_start_index: bool = True,
) -> RecursiveCharacterTextSplitter:
    """Create a configured `RecursiveCharacterTextSplitter` instance.

    Args:
        chunk_size: Maximum character length per chunk. Defaults to `Settings.chunk_size` (1000).
        chunk_overlap: Overlapping characters between consecutive chunks.
            Defaults to `Settings.chunk_overlap` (200).
        separators: Optional custom separator hierarchy used for recursive splitting.
        add_start_index: Whether to record each chunk's starting character offset in metadata.

    Returns:
        Configured `RecursiveCharacterTextSplitter`.

    Raises:
        InvalidSplitterConfigError: If `chunk_size` or `chunk_overlap` are invalid.
    """
    resolved_size, resolved_overlap = _resolve_chunk_config(chunk_size, chunk_overlap)
    chosen_separators = list(separators) if separators is not None else list(DEFAULT_SEPARATORS)

    if not chosen_separators:
        raise InvalidSplitterConfigError("separators must not be empty.")

    return RecursiveCharacterTextSplitter(
        chunk_size=resolved_size,
        chunk_overlap=resolved_overlap,
        separators=chosen_separators,
        add_start_index=add_start_index,
        strip_whitespace=True,
    )


def _validate_and_filter_documents(
    documents: Sequence[Document],
    *,
    raise_on_empty: bool,
) -> list[Document]:
    if isinstance(documents, (str, bytes)) or not isinstance(documents, Sequence):
        raise InvalidDocumentInputError(
            "documents must be a sequence of LangChain Document objects, "
            f"got {type(documents).__name__}."
        )

    if not documents:
        if raise_on_empty:
            raise InvalidDocumentInputError("Cannot split an empty list of documents.")
        return []

    valid_docs: list[Document] = []
    for index, doc in enumerate(documents):
        if not isinstance(doc, Document):
            raise InvalidDocumentInputError(
                f"Expected Document at index {index}, got {type(doc).__name__}."
            )
        if not isinstance(doc.page_content, str):
            raise InvalidDocumentInputError(
                f"Document at index {index} has non-string page_content "
                f"({type(doc.page_content).__name__})."
            )
        if doc.page_content.strip():
            # Copy metadata so splitting never mutates the caller's original Document objects.
            valid_docs.append(
                Document(page_content=doc.page_content, metadata=dict(doc.metadata))
            )

    if not valid_docs:
        if raise_on_empty:
            raise InvalidDocumentInputError(
                "No non-empty documents available to split."
            )
        return []

    return valid_docs


def split_documents(
    documents: Sequence[Document],
    *,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    separators: Sequence[str] | None = None,
    add_start_index: bool = True,
    raise_on_empty: bool = True,
) -> list[Document]:
    """Split loaded LangChain `Document` objects into smaller chunks.

    Preserves every original metadata field on each resulting chunk and adds
    `chunk_index` (when not already present) plus optional `start_index`.

    Args:
        documents: Sequence of loaded LangChain `Document` objects.
        chunk_size: Maximum character length per chunk (default: 1000 via config).
        chunk_overlap: Character overlap between adjacent chunks (default: 200 via config).
        separators: Optional custom separator hierarchy.
        add_start_index: Whether to store the start offset of each chunk in metadata.
        raise_on_empty: If `True`, raise `InvalidDocumentInputError` when the input list
            is empty or contains only blank documents; otherwise return `[]`.

    Returns:
        List of chunked LangChain `Document` objects.

    Raises:
        InvalidSplitterConfigError: If chunk configuration is invalid.
        InvalidDocumentInputError: If input documents are invalid or empty.
    """
    valid_docs = _validate_and_filter_documents(documents, raise_on_empty=raise_on_empty)
    if not valid_docs:
        return []

    splitter = create_text_splitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=separators,
        add_start_index=add_start_index,
    )

    chunks = splitter.split_documents(valid_docs)

    enriched_chunks: list[Document] = []
    for idx, chunk in enumerate(chunks):
        metadata = dict(chunk.metadata) if chunk.metadata else {}
        metadata.setdefault("chunk_index", idx)
        enriched_chunks.append(Document(page_content=chunk.page_content, metadata=metadata))

    return enriched_chunks
