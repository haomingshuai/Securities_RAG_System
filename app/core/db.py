"""SQLAlchemy engine and session factory (lazy, secrets-aware)."""

from __future__ import annotations

from collections.abc import Generator
from typing import Optional

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import get_settings

_engine: Optional[Engine] = None
_SessionLocal: Optional[sessionmaker] = None


def get_engine(force_refresh: bool = False) -> Engine:
    """Lazy-create engine so Streamlit Secrets 注入后的 DATABASE_URL 能生效。"""
    global _engine, _SessionLocal
    if _engine is not None and not force_refresh:
        return _engine

    settings = get_settings()
    _engine = create_engine(settings.database_url, pool_pre_ping=True)
    _SessionLocal = sessionmaker(
        bind=_engine,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )
    return _engine


def get_session_factory(force_refresh: bool = False) -> sessionmaker:
    get_engine(force_refresh=force_refresh)
    assert _SessionLocal is not None
    return _SessionLocal


def SessionLocal() -> Session:
    """兼容旧调用：SessionLocal() -> Session。"""
    return get_session_factory()()


def reset_engine() -> None:
    """Secrets / DATABASE_URL 变更后调用。"""
    global _engine, _SessionLocal
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _SessionLocal = None


def get_session() -> Generator[Session, None, None]:
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()
