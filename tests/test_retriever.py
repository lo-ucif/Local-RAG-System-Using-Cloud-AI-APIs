"""Tests for Phase 07 — Retrieval & Semantic Search service."""

from __future__ import annotations

import math
import re
from pathlib import Path
from unittest.mock import patch

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from langchain_core.vectorstores import VectorStoreRetriever

from app.core.config import Settings
from app.services.document_loader import load_documents_from_directory
from app.services.retriever import (
    DEFAULT_SEARCH_TYPE,
    DEFAULT_TOP_K,
    InvalidQueryError,
    InvalidRetrieverConfigError,
    RetrievalOperationError,
    format_retrieved_documents,
    get_retriever,
    retrieve_documents,
)
from app.services.text_splitter import split_documents
from app.services.vector_store import add_documents_to_vector_store, get_vector_store

FIXTURES_DIR = Path(__file__).parent / "fixtures"

# Fixed vocabulary so deterministic offline vectors preserve topical similarity
# inside ChromaDB's real similarity search index.
VOCAB = (
    "chromadb",
    "vector",
    "database",
    "pdf",
    "pypdfloader",
    "page",
    "metadata",
    "docx",
    "paragraph",
    "table",
    "rag",
    "retrieval",
    "cloud",
    "models",
    "splitting",
    "chunks",
    "fastapi",
    "endpoint",
)


class SemanticFakeEmbeddings(Embeddings):
    """Deterministic bag-of-words embeddings with L2 normalization for offline tests."""

    def _embed(self, text: str) -> list[float]:
        tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
        vec = [1.0 if word in tokens else 0.0 for word in VOCAB]
        norm = math.sqrt(sum(x * x for x in vec))
        if norm == 0.0:
            # Avoid zero vector so distance calculations remain well-defined
            return [1.0 / math.sqrt(len(VOCAB))] * len(VOCAB)
        return [x / norm for x in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def _seed_persistent_store(persist_dir: Path, embeddings: Embeddings) -> list[Document]:
    """Load, split, and persist sample documents plus a ChromaDB doc into ChromaDB."""
    loaded_docs = load_documents_from_directory(FIXTURES_DIR)
    extra_docs = [
        Document(
            page_content=(
                "ChromaDB is a persistent vector database that stores document chunks, "
                "vector embeddings, and metadata for fast semantic retrieval."
            ),
            metadata={
                "source": str(persist_dir / "chromadb_guide.txt"),
                "filename": "chromadb_guide.txt",
                "file_path": str(persist_dir / "chromadb_guide.txt"),
                "file_type": "txt",
            },
        ),
        Document(
            page_content=(
                "FastAPI powers backend REST endpoints that will expose the RAG pipeline "
                "to client applications."
            ),
            metadata={
                "source": str(persist_dir / "api_notes.txt"),
                "filename": "api_notes.txt",
                "file_path": str(persist_dir / "api_notes.txt"),
                "file_type": "txt",
            },
        ),
    ]
    chunks = split_documents([*loaded_docs, *extra_docs])
    store = get_vector_store(
        collection_name="rag_documents",
        persist_directory=persist_dir,
        embedding_function=embeddings,
    )
    add_documents_to_vector_store(chunks, vector_store=store)
    return chunks


def test_default_retrieval_config_matches_spec() -> None:
    cfg = Settings(_env_file=None)  # type: ignore[call-arg]
    assert cfg.retrieval_top_k == DEFAULT_TOP_K == 3
    assert DEFAULT_SEARCH_TYPE == "similarity"


def test_get_retriever_reuses_phase_05_and_06_configuration(tmp_path: Path) -> None:
    cfg = Settings(
        _env_file=None,  # type: ignore[call-arg]
        CHROMA_PERSIST_DIR=str(tmp_path / "chroma_db"),
    )
    fake_embeddings = SemanticFakeEmbeddings()
    with patch(
        "app.services.vector_store.get_embeddings_model",
        return_value=fake_embeddings,
    ) as mock_get:
        retriever = get_retriever(settings=cfg)
        assert isinstance(retriever, VectorStoreRetriever)
        mock_get.assert_called_once()


def test_semantic_search_retrieves_top_3_and_displays_results(tmp_path: Path) -> None:
    persist_dir = tmp_path / "chroma_db"
    embeddings = SemanticFakeEmbeddings()
    _seed_persistent_store(persist_dir, embeddings)

    # Connect to the existing persistent ChromaDB database
    retriever = get_retriever(
        collection_name="rag_documents",
        persist_directory=persist_dir,
        embedding_function=embeddings,
    )
    assert isinstance(retriever, VectorStoreRetriever)
    assert retriever.search_type == "similarity"
    assert retriever.search_kwargs["k"] == 3

    # Send a natural-language query and retrieve top 3 relevant chunks
    query = "How does ChromaDB store vector embeddings and metadata?"
    results = retrieve_documents(query, retriever=retriever)

    assert len(results) == 3
    assert all(isinstance(doc, Document) for doc in results)
    assert all(doc.page_content.strip() for doc in results)
    assert all("filename" in doc.metadata and "source" in doc.metadata for doc in results)

    # Most relevant chunk should come from chromadb_guide.txt
    assert results[0].metadata["filename"] == "chromadb_guide.txt"
    assert "ChromaDB is a persistent vector database" in results[0].page_content

    # Display retrieved documents and metadata clearly
    formatted = format_retrieved_documents(results)
    print(f"\nQuery: {query}\n\n{formatted}")
    assert "[1] Metadata:" in formatted
    assert "filename=chromadb_guide.txt" in formatted


def test_custom_top_k_is_respected(tmp_path: Path) -> None:
    persist_dir = tmp_path / "chroma_db"
    embeddings = SemanticFakeEmbeddings()
    _seed_persistent_store(persist_dir, embeddings)

    results = retrieve_documents(
        "PDF loading with PyPDFLoader and page metadata",
        top_k=2,
        collection_name="rag_documents",
        persist_directory=persist_dir,
        embedding_function=embeddings,
    )
    assert len(results) == 2
    assert results[0].metadata["file_type"] == "pdf"
    assert "page" in results[0].metadata


@pytest.mark.parametrize("bad_query", ["", "   ", "\n\t  ", None, 123])
def test_empty_or_invalid_query_raises_error(bad_query: object) -> None:
    with pytest.raises(InvalidQueryError):
        retrieve_documents(bad_query)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_k", [0, -1, True, 2.5, "3"])
def test_invalid_top_k_raises_error(bad_k: object) -> None:
    with pytest.raises(InvalidRetrieverConfigError):
        get_retriever(top_k=bad_k, embedding_function=SemanticFakeEmbeddings())  # type: ignore[arg-type]


def test_invalid_search_type_raises_error() -> None:
    with pytest.raises(InvalidRetrieverConfigError):
        get_retriever(search_type="unsupported_mode", embedding_function=SemanticFakeEmbeddings())


def test_retrieval_error_is_wrapped_cleanly() -> None:
    class BrokenRetriever(BaseRetriever):
        def _get_relevant_documents(self, query: str, *, run_manager: object = None) -> list[Document]:  # type: ignore[override]
            raise RuntimeError("chroma backend unavailable")

    with pytest.raises(RetrievalOperationError, match="chroma backend unavailable"):
        retrieve_documents("test query", retriever=BrokenRetriever())


def test_format_retrieved_documents_handles_empty_list() -> None:
    assert format_retrieved_documents([]) == "No relevant documents found."
