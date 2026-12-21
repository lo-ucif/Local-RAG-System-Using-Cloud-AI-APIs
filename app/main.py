"""FastAPI application entrypoint for the RAG backend."""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.v1.router import api_router
from app.core.config import get_settings
from app.core.database import check_db_connection, init_db, is_postgresql_url
from app.core.security import InvalidTokenError, MissingSecretKeyError
from app.memory.chat_history import (
    InvalidSessionIdError,
    SessionAlreadyExistsError,
    SessionNotFoundError,
)
from app.services.document_loader import (
    CorruptedDocumentError,
    DocumentNotFoundError,
    EmptyDocumentError,
    UnsupportedFileTypeError,
)
from app.services.document_service import (
    DocumentRecordNotFoundError,
    DocumentUploadTooLargeError,
)
from app.services.embedding_service import (
    EmbeddingConnectionError,
    EmbeddingRateLimitError,
    EmbeddingServiceError,
    InvalidEmbeddingAPIKeyError,
    InvalidEmbeddingInputError,
    MissingEmbeddingAPIKeyError,
)
from app.services.llm_client import (
    InvalidAPIKeyError,
    LLMClientError,
    LLMConnectionError,
    LLMRateLimitError,
    MissingAPIKeyError,
)
from app.services.rag_chain import RAGChainError
from app.services.retriever import (
    InvalidQueryError,
    InvalidRetrieverConfigError,
    RetrieverError,
)
from app.services.text_splitter import TextSplitterError
from app.services.vector_store import (
    InvalidVectorStoreInputError,
    VectorStoreError,
)

logger = logging.getLogger(__name__)


def _error_response(status_code: int, error: str, detail: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": error, "detail": detail},
    )


def _register_exception_handlers(application: FastAPI) -> None:
    bad_request_types = (
        InvalidQueryError,
        InvalidSessionIdError,
        InvalidRetrieverConfigError,
        UnsupportedFileTypeError,
        EmptyDocumentError,
        CorruptedDocumentError,
        InvalidVectorStoreInputError,
        InvalidEmbeddingInputError,
        TextSplitterError,
    )
    not_found_types = (
        SessionNotFoundError,
        DocumentRecordNotFoundError,
        DocumentNotFoundError,
    )
    rate_limit_types = (LLMRateLimitError, EmbeddingRateLimitError)
    service_unavailable_types = (
        MissingAPIKeyError,
        MissingEmbeddingAPIKeyError,
        MissingSecretKeyError,
        LLMConnectionError,
        EmbeddingConnectionError,
    )
    bad_gateway_types = (
        InvalidAPIKeyError,
        InvalidEmbeddingAPIKeyError,
        LLMClientError,
        EmbeddingServiceError,
        VectorStoreError,
        RetrieverError,
        RAGChainError,
    )

    @application.exception_handler(InvalidTokenError)
    async def handle_invalid_token(_: Request, exc: InvalidTokenError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_401_UNAUTHORIZED,
            content={"error": type(exc).__name__, "detail": str(exc)},
            headers={"WWW-Authenticate": "Bearer"},
        )

    @application.exception_handler(DocumentUploadTooLargeError)
    async def handle_too_large(_: Request, exc: DocumentUploadTooLargeError) -> JSONResponse:
        return _error_response(status.HTTP_413_CONTENT_TOO_LARGE, type(exc).__name__, str(exc))

    @application.exception_handler(SessionAlreadyExistsError)
    async def handle_conflict(_: Request, exc: SessionAlreadyExistsError) -> JSONResponse:
        return _error_response(status.HTTP_409_CONFLICT, type(exc).__name__, str(exc))

    for exc_type in bad_request_types:

        @application.exception_handler(exc_type)
        async def handle_bad_request(_: Request, exc: Exception) -> JSONResponse:
            return _error_response(status.HTTP_400_BAD_REQUEST, type(exc).__name__, str(exc))

    for exc_type in not_found_types:

        @application.exception_handler(exc_type)
        async def handle_not_found(_: Request, exc: Exception) -> JSONResponse:
            return _error_response(status.HTTP_404_NOT_FOUND, type(exc).__name__, str(exc))

    for exc_type in rate_limit_types:

        @application.exception_handler(exc_type)
        async def handle_rate_limit(_: Request, exc: Exception) -> JSONResponse:
            return _error_response(status.HTTP_429_TOO_MANY_REQUESTS, type(exc).__name__, str(exc))

    for exc_type in service_unavailable_types:

        @application.exception_handler(exc_type)
        async def handle_unavailable(_: Request, exc: Exception) -> JSONResponse:
            return _error_response(
                status.HTTP_503_SERVICE_UNAVAILABLE, type(exc).__name__, str(exc)
            )

    for exc_type in bad_gateway_types:

        @application.exception_handler(exc_type)
        async def handle_bad_gateway(_: Request, exc: Exception) -> JSONResponse:
            return _error_response(status.HTTP_502_BAD_GATEWAY, type(exc).__name__, str(exc))

    @application.exception_handler(Exception)
    async def handle_unexpected(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled server error: %s", type(exc).__name__)
        return _error_response(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            "InternalServerError",
            "An unexpected internal server error occurred.",
        )


@asynccontextmanager
async def _lifespan(application: FastAPI) -> AsyncGenerator[None]:
    settings_provider = application.dependency_overrides.get(get_settings, get_settings)
    db_url = settings_provider().get_database_url()
    # PostgreSQL schemas are managed explicitly via Alembic migrations.
    if not is_postgresql_url(db_url):
        init_db(db_url)
    yield


def create_app() -> FastAPI:
    """Build and configure the FastAPI application."""
    settings = get_settings()

    application = FastAPI(
        title="RAG API",
        description=(
            "Modular Retrieval-Augmented Generation (RAG) REST API built with "
            "FastAPI, LangChain, ChromaDB, JWT authentication (Argon2 + PyJWT), "
            "and cloud AI APIs. Use Bearer JWT tokens obtained from "
            "`POST /api/v1/auth/login` to access protected endpoints."
        ),
        version="0.1.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=_lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    _register_exception_handlers(application)
    application.include_router(api_router)

    @application.get("/health", tags=["Health"], summary="Service health check")
    def health_check() -> dict[str, str]:
        return {
            "status": "ok",
            "version": application.version,
            "environment": settings.app_env,
        }

    @application.get("/health/db", tags=["Health"], summary="Database connectivity check")
    def database_health_check() -> JSONResponse:
        settings_provider = application.dependency_overrides.get(get_settings, get_settings)
        db_url = settings_provider().get_database_url()
        try:
            info = check_db_connection(db_url)
        except RuntimeError:
            return _error_response(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                "DatabaseUnavailable",
                "Unable to connect to the database.",
            )
        return JSONResponse(status_code=status.HTTP_200_OK, content=info)

    return application


app = create_app()
