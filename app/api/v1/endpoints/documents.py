"""Document management API endpoints."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, File, UploadFile, status

from app.api.dependencies import get_document_service
from app.core.config import Settings, get_settings
from app.schemas.document import (
    DocumentDeleteResponse,
    DocumentListResponse,
    DocumentUploadResponse,
)
from app.services.document_service import DocumentService, DocumentUploadTooLargeError

router = APIRouter(prefix="/documents", tags=["Documents"])


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and index a PDF, DOCX, or TXT document",
)
async def upload_document(
    file: Annotated[UploadFile, File(description="Supported file: .pdf, .docx, or .txt")],
    document_service: Annotated[DocumentService, Depends(get_document_service)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> DocumentUploadResponse:
    """Validate, load, split, embed, and store an uploaded document in ChromaDB."""
    max_bytes = settings.max_upload_size_bytes
    content = await file.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise DocumentUploadTooLargeError(
            f"Uploaded file exceeds maximum allowed size of {settings.max_upload_size_mb} MB."
        )

    record = document_service.ingest_upload(file.filename, content)
    return DocumentUploadResponse(
        document=record,
        message=f"Document '{record.filename}' uploaded and indexed successfully.",
    )


@router.get(
    "",
    response_model=DocumentListResponse,
    status_code=status.HTTP_200_OK,
    summary="List all indexed documents",
)
def list_documents(
    document_service: Annotated[DocumentService, Depends(get_document_service)],
) -> DocumentListResponse:
    """Return metadata for every document currently stored in ChromaDB."""
    documents = document_service.list_documents()
    return DocumentListResponse(documents=documents, total=len(documents))


@router.delete(
    "/{document_id}",
    response_model=DocumentDeleteResponse,
    status_code=status.HTTP_200_OK,
    summary="Delete an indexed document and its chunks",
)
def delete_document(
    document_id: str,
    document_service: Annotated[DocumentService, Depends(get_document_service)],
) -> DocumentDeleteResponse:
    """Remove a document's chunks from ChromaDB and its stored file from disk."""
    deleted_chunks = document_service.delete_document(document_id)
    return DocumentDeleteResponse(
        document_id=document_id,
        deleted_chunks=deleted_chunks,
        message=f"Deleted document '{document_id}' ({deleted_chunks} chunk(s)).",
    )
