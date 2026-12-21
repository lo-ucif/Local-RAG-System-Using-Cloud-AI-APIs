"""SQLAlchemy database configuration, declarative Base, and session factory.

Supports Neon/PostgreSQL via `DATABASE_URL` (automatically normalizing
`postgres://` / `postgresql://` to `postgresql+psycopg://` for psycopg v3)
and falls back to a local SQLite database (`data/app.db`) when `DATABASE_URL`
is not set.
"""

from __future__ import annotations

from collections.abc import Generator
from functools import lru_cache
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, create_engine, inspect, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import get_settings


class Base(DeclarativeBase):
    """Shared SQLAlchemy declarative base for relational models."""


def normalize_database_url(database_url: str) -> str:
    """Normalize PostgreSQL URLs to use the installed `psycopg` v3 driver."""
    cleaned = database_url.strip()
    if cleaned.startswith("postgres://"):
        return "postgresql+psycopg://" + cleaned.removeprefix("postgres://")
    if cleaned.startswith("postgresql://"):
        return "postgresql+psycopg://" + cleaned.removeprefix("postgresql://")
    return cleaned


def _ensure_sqlite_parent_dir(database_url: str) -> None:
    if database_url.startswith("sqlite:///") and not database_url.startswith("sqlite:///:memory:"):
        raw_path = database_url.removeprefix("sqlite:///")
        Path(raw_path).parent.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=4)
def build_engine(database_url: str) -> Engine:
    """Create and cache a SQLAlchemy engine tuned for Neon PostgreSQL or SQLite."""
    normalized = normalize_database_url(database_url)
    _ensure_sqlite_parent_dir(normalized)

    connect_args: dict[str, Any] = {}
    engine_kwargs: dict[str, Any] = {}

    if normalized.startswith("sqlite"):
        connect_args["check_same_thread"] = False
    else:
        # Serverless PostgreSQL (Neon) pool settings: pre-ping handles cold wakes,
        # recycle prevents stale pooled connections after idle suspension.
        engine_kwargs.update(
            {
                "pool_pre_ping": True,
                "pool_size": 5,
                "max_overflow": 10,
                "pool_recycle": 300,
            }
        )

    return create_engine(normalized, connect_args=connect_args, **engine_kwargs)


def get_engine(database_url: str | None = None) -> Engine:
    """Return the cached engine for the configured (or overridden) database URL."""
    resolved_url = normalize_database_url(database_url or get_settings().get_database_url())
    return build_engine(resolved_url)


def get_session_factory(database_url: str | None = None) -> sessionmaker[Session]:
    """Return a SQLAlchemy session factory bound to the target engine."""
    engine = get_engine(database_url)
    return sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)


def is_postgresql_url(database_url: str | None = None) -> bool:
    """Return True when the active database URL targets PostgreSQL."""
    resolved = normalize_database_url(database_url or get_settings().get_database_url())
    return resolved.startswith("postgresql")


def init_db(database_url: str | None = None) -> None:
    """Register all ORM models and create missing tables (safe/non-destructive)."""
    import app.models.conversation_db
    import app.models.document_record
    import app.models.user  # noqa: F401

    engine = get_engine(database_url)
    Base.metadata.create_all(bind=engine)


def check_db_connection(database_url: str | None = None) -> dict[str, str]:
    """Verify database connectivity without exposing credentials or host details."""
    engine = get_engine(database_url)
    dialect = engine.dialect.name
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
            version_info = ""
            if dialect == "postgresql":
                raw_version = str(conn.execute(text("SELECT version()")).scalar() or "")
                version_info = " ".join(raw_version.split()[:2])
    except SQLAlchemyError as exc:
        raise RuntimeError(f"Database connectivity check failed ({dialect}).") from exc

    payload = {"status": "connected", "database": dialect}
    if version_info:
        payload["version"] = version_info
    return payload


def list_existing_tables(database_url: str | None = None) -> list[str]:
    """Return sorted list of table names currently present in the target database."""
    engine = get_engine(database_url)
    return sorted(inspect(engine).get_table_names())


def get_db() -> Generator[Session]:
    """FastAPI dependency yielding a scoped SQLAlchemy database session."""
    session_factory = get_session_factory()
    db = session_factory()
    try:
        yield db
    finally:
        db.close()
