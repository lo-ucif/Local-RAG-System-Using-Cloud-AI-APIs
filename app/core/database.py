"""SQLAlchemy database configuration, declarative Base, and session factory.

Supports PostgreSQL via `DATABASE_URL` (e.g., `postgresql+psycopg://...`) and
falls back to a local SQLite database (`data/app.db`) when `DATABASE_URL` is
not set so development and tests work cleanly out of the box.
"""

from __future__ import annotations

from collections.abc import Generator
from functools import lru_cache
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import get_settings


class Base(DeclarativeBase):
    """Shared SQLAlchemy declarative base for relational models."""


def _ensure_sqlite_parent_dir(database_url: str) -> None:
    if database_url.startswith("sqlite:///") and not database_url.startswith("sqlite:///:memory:"):
        raw_path = database_url.removeprefix("sqlite:///")
        Path(raw_path).parent.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=4)
def build_engine(database_url: str) -> Engine:
    """Create and cache a SQLAlchemy engine for the given database URL."""
    _ensure_sqlite_parent_dir(database_url)
    connect_args: dict[str, Any] = {}
    engine_kwargs: dict[str, Any] = {"pool_pre_ping": True}

    if database_url.startswith("sqlite"):
        connect_args["check_same_thread"] = False
        engine_kwargs.pop("pool_pre_ping", None)

    return create_engine(database_url, connect_args=connect_args, **engine_kwargs)


def get_engine(database_url: str | None = None) -> Engine:
    """Return the cached engine for the configured (or overridden) database URL."""
    resolved_url = database_url or get_settings().get_database_url()
    return build_engine(resolved_url)


def get_session_factory(database_url: str | None = None) -> sessionmaker[Session]:
    """Return a SQLAlchemy session factory bound to the target engine."""
    engine = get_engine(database_url)
    return sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)


def init_db(database_url: str | None = None) -> None:
    """Create relational database tables if they do not already exist."""
    # Import models so their tables are registered on Base.metadata.
    import app.models.user  # noqa: F401

    engine = get_engine(database_url)
    Base.metadata.create_all(bind=engine)


def get_db() -> Generator[Session]:
    """FastAPI dependency yielding a scoped SQLAlchemy database session."""
    session_factory = get_session_factory()
    db = session_factory()
    try:
        yield db
    finally:
        db.close()
