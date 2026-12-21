"""Pydantic schemas for the Document Management API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class DocumentRecord(BaseModel):
    """Metadata describing an indexed document stored in ChromaDB."""

    document_id: str
    filename: str
    file_type: str
    file_size_bytes: int | None = Field(default=None, ge=0)
    chunk_count: int = Field(ge=0)
    uploaded_at: str | None = None
    chunks_added: int | None = Field(default=None, ge=0)
    chunks_skipped: int | None = Field(default=None, ge=0)


class DocumentUploadResponse(BaseModel):
    """Response body for `POST /api/v1/documents/upload`."""

    document: DocumentRecord
    message: str


class DocumentListResponse(BaseModel):
    """Response body for `GET /api/v1/documents`."""

    documents: list[DocumentRecord]
    total: int = Field(ge=0)


class DocumentDeleteResponse(BaseModel):
    """Response body for `DELETE /api/v1/documents/{document_id}`."""

    document_id: str
    deleted_chunks: int = Field(ge=0)
    message: str
