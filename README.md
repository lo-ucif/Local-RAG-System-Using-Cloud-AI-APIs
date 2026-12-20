# RAG Project

A modular Retrieval-Augmented Generation (RAG) backend built with Python 3.13, FastAPI, LangChain, ChromaDB, and cloud AI APIs (OpenAI or Gemini).

## Current Status

**Phase 01 — Environment Setup (complete).**  
No RAG logic or AI API integration has been implemented yet.

## Tech Stack

- **Python:** 3.13 (managed and pinned via `uv`)
- **Package Management:** `uv` (`pyproject.toml` + `uv.lock`)
- **Backend Framework:** FastAPI + Uvicorn
- **RAG Framework:** LangChain
- **Vector Store:** ChromaDB
- **AI Providers:** Cloud AI APIs only (OpenAI or Gemini — no Ollama, no local LLMs, no LangGraph)

## Project Structure

```text
rag-project/
├── app/
│   ├── core/        # Configuration, settings, and shared utilities
│   ├── api/         # FastAPI route handlers / endpoints
│   ├── services/    # Business logic and future RAG pipeline services
│   └── schemas/     # Pydantic request/response models
├── data/
│   └── documents/   # Source documents for future ingestion (git-ignored)
├── tests/           # Automated test suite
├── .env.example     # Environment variable template (no real secrets)
├── .gitignore       # Git ignore rules
├── .python-version  # Pinned Python version (3.13)
├── pyproject.toml   # Project metadata and dependencies
├── uv.lock          # Deterministic dependency lockfile
└── README.md
```

## Setup

1. Ensure `uv` is installed and available on your `PATH`.
2. Sync the virtual environment and dependencies:
   ```powershell
   uv sync
   ```
3. Copy `.env.example` to `.env` when you are ready to configure cloud API keys in a later phase:
   ```powershell
   Copy-Item .env.example .env
   ```
rag-project
## Useful Commands

```powershell
# Verify Python version inside the uv environment
uv run python --version

# Run linter
uv run ruff check .

# Run tests
uv run pytest
```
