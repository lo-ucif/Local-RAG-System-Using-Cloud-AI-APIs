"""Document ingestion, listing, and deletion orchestration service.

Connects uploaded files to the existing Phase 03–06 services:
    Upload validation -> Save to disk -> Document Loader -> Text Splitter
    -> Embeddings (via ChromaDB vector store) -> Persistent ChromaDB
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import PROJECT_ROOT, Settings, get_settings
from app.models.document_record import DocumentRecordModel
from app.schemas.document import DocumentRecord
from app.services.document_loader import (
    SUPPORTED_EXTENSIONS,
    EmptyDocumentError,
    UnsupportedFileTypeError,
    load_document,
)
from app.services.text_splitter import split_documents
from app.services.vector_store import (
    VectorStoreOperationError,
    add_documents_to_vector_store,
    get_vector_store,
)


class DocumentServiceError(Exception):
    """Base exception for document management service failures."""


class DocumentRecordNotFoundError(DocumentServiceError):
    """Raised when a requested `document_id` does not exist in ChromaDB."""


class DocumentUploadTooLargeError(DocumentServiceError):
    """Raised when an uploaded file exceeds `MAX_UPLOAD_SIZE_MB`."""


def _sanitize_filename(filename: str | None) -> str:
    if not filename or not filename.strip():
        raise UnsupportedFileTypeError("Uploaded file must have a valid filename.")
    # Prevent path traversal by keeping only the final filename component.
    clean_name = Path(filename).name.strip()
    if not clean_name or clean_name in {".", ".."}:
        raise UnsupportedFileTypeError("Uploaded file must have a valid filename.")
    return clean_name


def _compute_document_id(content: bytes, filename: str, owner_id: str | None = None) -> str:
    """Compute a stable document ID scoped to filename, content, and optional owner."""
    digest = hashlib.sha256()
    if owner_id is not None:
        digest.update(owner_id.encode())
        digest.update(b"\0")
    digest.update(filename.lower().encode())
    digest.update(b"\0")
    digest.update(content)
    return digest.hexdigest()[:16]


class DocumentService:
    """Orchestrates document upload, indexing, listing, and deletion."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        documents_dir: str | Path | None = None,
        vector_store: Chroma | None = None,
        embedding_function: Embeddings | None = None,
        persist_directory: str | Path | None = None,
        collection_name: str | None = None,
        session_factory: sessionmaker[Session] | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        raw_docs_dir = (
            Path(documents_dir)
            if documents_dir is not None
            else Path(self._settings.documents_dir)
        )
        self._documents_dir = (
            raw_docs_dir if raw_docs_dir.is_absolute() else PROJECT_ROOT / raw_docs_dir
        ).resolve()
        self._vector_store = vector_store
        self._embedding_function = embedding_function
        self._persist_directory = persist_directory
        self._collection_name = collection_name
        self._session_factory = session_factory

    def _get_store(self) -> Chroma:
        if self._vector_store is not None:
            return self._vector_store
        return get_vector_store(
            collection_name=self._collection_name,
            persist_directory=self._persist_directory,
            embedding_function=self._embedding_function,
            settings=self._settings,
        )

    def ingest_upload(
        self,
        filename: str | None,
        content: bytes,
        *,
        owner_id: str | None = None,
    ) -> DocumentRecord:
        """Validate, persist, load, split, embed, and store an uploaded document."""
        clean_name = _sanitize_filename(filename)
        extension = Path(clean_name).suffix.lower()
        if extension not in SUPPORTED_EXTENSIONS:
            supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
            raise UnsupportedFileTypeError(
                f"Unsupported file extension '{extension or '<none>'}' for '{clean_name}'. "
                f"Supported extensions: {supported}."
            )

        if not content:
            raise EmptyDocumentError(f"Uploaded file '{clean_name}' is empty.")

        max_bytes = self._settings.max_upload_size_bytes
        if len(content) > max_bytes:
            raise DocumentUploadTooLargeError(
                f"Uploaded file '{clean_name}' ({len(content)} bytes) exceeds maximum "
                f"allowed size of {self._settings.max_upload_size_mb} MB."
            )

        document_id = _compute_document_id(content, clean_name, owner_id=owner_id)
        self._documents_dir.mkdir(parents=True, exist_ok=True)
        stored_path = self._documents_dir / f"{document_id}_{clean_name}"
        existed_before = stored_path.exists()
        uploaded_at_dt = datetime.now(UTC)
        uploaded_at = uploaded_at_dt.isoformat()

        stored_path.write_bytes(content)
        try:
            # Phase 03: Load document
            loaded_docs = load_document(stored_path)

            # Phase 04: Split into chunks
            chunks = split_documents(loaded_docs)

            # Attach clean document-level citation metadata while preserving loader metadata
            tagged_chunks: list[Document] = []
            for chunk in chunks:
                metadata = dict(chunk.metadata)
                metadata["document_id"] = document_id
                metadata["filename"] = clean_name
                metadata["file_size_bytes"] = len(content)
                metadata["uploaded_at"] = uploaded_at
                if owner_id is not None:
                    metadata["owner_id"] = owner_id
                tagged_chunks.append(Document(page_content=chunk.page_content, metadata=metadata))

            # Phase 05 & 06: Generate embeddings (via Phase 05 model) & store in ChromaDB
            storage_result = add_documents_to_vector_store(
                tagged_chunks,
                vector_store=self._get_store(),
            )

            # Persist document metadata in PostgreSQL/SQLite (vectors remain in ChromaDB).
            if self._session_factory is not None and owner_id is not None:
                with self._session_factory() as db:
                    existing_doc = db.get(DocumentRecordModel, document_id)
                    if existing_doc is None:
                        db.add(
                            DocumentRecordModel(
                                id=document_id,
                                owner_id=owner_id,
                                filename=clean_name,
                                file_type=extension.lstrip("."),
                                file_size_bytes=len(content),
                                chunk_count=len(tagged_chunks),
                                storage_path=str(stored_path),
                                uploaded_at=uploaded_at_dt,
                            )
                        )
                    else:
                        existing_doc.chunk_count = len(tagged_chunks)
                        existing_doc.uploaded_at = uploaded_at_dt
                    db.commit()
        except Exception:
            if not existed_before and stored_path.exists():
                stored_path.unlink(missing_ok=True)
            raise

        return DocumentRecord(
            document_id=document_id,
            filename=clean_name,
            file_type=extension.lstrip("."),
            file_size_bytes=len(content),
            chunk_count=len(tagged_chunks),
            uploaded_at=uploaded_at,
            chunks_added=len(storage_result.added_ids),
            chunks_skipped=len(storage_result.skipped_ids),
        )

    def list_documents(self, *, owner_id: str | None = None) -> list[DocumentRecord]:
        """List documents from PostgreSQL metadata (or ChromaDB if no DB session factory)."""
        if self._session_factory is not None:
            stmt = select(DocumentRecordModel).order_by(DocumentRecordModel.filename.asc())
            if owner_id is not None:
                stmt = stmt.where(DocumentRecordModel.owner_id == owner_id)
            with self._session_factory() as db:
                rows = db.scalars(stmt).all()
                return [
                    DocumentRecord(
                        document_id=row.id,
                        filename=row.filename,
                        file_type=row.file_type,
                        file_size_bytes=row.file_size_bytes,
                        chunk_count=row.chunk_count,
                        uploaded_at=row.uploaded_at.isoformat() if row.uploaded_at else None,
                    )
                    for row in rows
                ]

        store = self._get_store()
        try:
            if owner_id is not None:
                result = store.get(where={"owner_id": owner_id}, include=["metadatas"])
            else:
                result = store.get(include=["metadatas"])
        except Exception as exc:
            raise VectorStoreOperationError(
                f"Failed to list documents from ChromaDB: {exc}"
            ) from exc

        metadatas: list[dict[str, Any]] = result.get("metadatas") or []
        grouped: dict[str, dict[str, Any]] = defaultdict(
            lambda: {
                "filename": "unknown",
                "file_type": "unknown",
                "file_size_bytes": None,
                "chunk_count": 0,
                "uploaded_at": None,
            }
        )

        for meta in metadatas:
            if not meta:
                continue
            doc_id = meta.get("document_id") or meta.get("filename") or meta.get("source")
            if not doc_id:
                continue
            entry = grouped[str(doc_id)]
            entry["chunk_count"] += 1
            if meta.get("filename"):
                entry["filename"] = str(meta["filename"])
            if meta.get("file_type"):
                entry["file_type"] = str(meta["file_type"])
            if isinstance(meta.get("file_size_bytes"), int):
                entry["file_size_bytes"] = meta["file_size_bytes"]
            if meta.get("uploaded_at"):
                entry["uploaded_at"] = str(meta["uploaded_at"])

        return [
            DocumentRecord(document_id=doc_id, **data)
            for doc_id, data in sorted(grouped.items(), key=lambda item: item[1]["filename"])
        ]

    def delete_document(
        self,
        document_id: str,
        *,
        owner_id: str | None = None,
    ) -> int:
        """Delete a document's chunks from ChromaDB and its stored file from disk.

        When `owner_id` is provided, deletion is restricted to chunks owned by that user.
        """
        cleaned_id = document_id.strip()
        if not cleaned_id:
            raise DocumentRecordNotFoundError("document_id must not be empty.")

        where_filter: dict[str, Any] = (
            {"$and": [{"document_id": cleaned_id}, {"owner_id": owner_id}]}
            if owner_id is not None
            else {"document_id": cleaned_id}
        )

        store = self._get_store()
        try:
            existing = store.get(where=where_filter, include=[])
            matching_ids: list[str] = existing.get("ids") or []
            if not matching_ids:
                raise DocumentRecordNotFoundError(
                    f"Document '{cleaned_id}' was not found."
                )
            store.delete(ids=matching_ids)
        except DocumentRecordNotFoundError:
            raise
        except Exception as exc:
            raise VectorStoreOperationError(
                f"Failed to delete document '{cleaned_id}' from ChromaDB: {exc}"
            ) from exc

        if self._documents_dir.is_dir():
            for file_path in self._documents_dir.glob(f"{cleaned_id}_*"):
                if file_path.is_file():
                    file_path.unlink(missing_ok=True)

        if self._session_factory is not None:
            with self._session_factory() as db:
                row = db.get(DocumentRecordModel, cleaned_id)
                if row is not None and (owner_id is None or row.owner_id == owner_id):
                    db.delete(row)
                    db.commit()

        return len(matching_ids)
