"""SQLAlchemy engine and session factory (lazy, secrets-aware)."""

from __future__ import annotations

import logging
from collections.abc import Generator
from typing import Any, Mapping, Optional

from sqlalchemy import Engine, create_engine
from sqlalchemy.engine.url import make_url
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import (
    ConfigError,
    mask_database_url,
    resolve_database_url,
)

logger = logging.getLogger(__name__)

_engine: Optional[Engine] = None
_SessionLocal: Optional[sessionmaker] = None
_bound_url: str = ""


def get_engine(
    force_refresh: bool = False,
    secrets: Optional[Mapping[str, Any]] = None,
) -> Engine:
    """
    Lazy-create engine。
    DATABASE_URL 优先 st.secrets → 环境变量 → .env；
    为空/无效时抛出 ConfigError（带明确中文提示），避免含糊的 URL parse 崩溃。
    """
    global _engine, _SessionLocal, _bound_url

    try:
        database_url = resolve_database_url(secrets)
    except ConfigError:
        raise
    except Exception as exc:
        raise ConfigError(
            f"读取 DATABASE_URL 失败: {exc}\n"
            "请检查 Streamlit Secrets 或环境变量是否配置正确。"
        ) from exc

    # 二次用 SQLAlchemy 解析，捕获空串/坏串
    try:
        make_url(database_url)
    except Exception as exc:
        raise ConfigError(
            "无法解析 DATABASE_URL（SQLAlchemy make_url 失败）。\n"
            f"原因: {exc}\n"
            f"当前值预览: {mask_database_url(database_url)}\n"
            "请确认 Secrets 中是完整连接串，且密码不含未转义的特殊字符。"
        ) from exc

    if _engine is not None and not force_refresh and _bound_url == database_url:
        return _engine

    if _engine is not None:
        _engine.dispose()

    logger.info("Connecting database: %s", mask_database_url(database_url))
    try:
        _engine = create_engine(database_url, pool_pre_ping=True)
    except Exception as exc:
        raise ConfigError(
            f"create_engine 失败: {exc}\n"
            f"DATABASE_URL 预览: {mask_database_url(database_url)}"
        ) from exc

    _SessionLocal = sessionmaker(
        bind=_engine,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )
    _bound_url = database_url
    return _engine


def get_session_factory(
    force_refresh: bool = False,
    secrets: Optional[Mapping[str, Any]] = None,
) -> sessionmaker:
    get_engine(force_refresh=force_refresh, secrets=secrets)
    assert _SessionLocal is not None
    return _SessionLocal


def SessionLocal(secrets: Optional[Mapping[str, Any]] = None) -> Session:
    """兼容旧调用：SessionLocal() -> Session。"""
    return get_session_factory(secrets=secrets)()


def reset_engine() -> None:
    """Secrets / DATABASE_URL 变更后调用。"""
    global _engine, _SessionLocal, _bound_url
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _SessionLocal = None
    _bound_url = ""


def get_session() -> Generator[Session, None, None]:
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()
