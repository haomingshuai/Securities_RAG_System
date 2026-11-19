"""Application settings: OS env vars first, then local .env fallback."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Optional

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"


class Settings(BaseSettings):
    """
    优先级（高 → 低）：
      1. 进程环境变量（Streamlit Cloud / 系统 Secrets 注入后）
      2. 本地 .env（仅开发机）
      3. 代码内默认值
    """

    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE) if ENV_FILE.exists() else None,
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
        # pydantic-settings：环境变量默认覆盖 env_file
        case_sensitive=False,
    )

    database_url: str = (
        "postgresql+psycopg2://securities:securities_pass@localhost:5432/securities_rag"
    )
    dashscope_api_key: str = ""
    embedding_model: str = "qwen3.7-text-embedding-flash"
    embedding_dim: int = 1024
    llm_model: str = "qwen-plus"
    rag_top_k: int = 3

    raw_pdfs_dir: Path = PROJECT_ROOT / "data" / "raw_pdfs"
    chunk_size: int = 500
    chunk_overlap: int = 50
    embedding_batch_size: int = 10


def _set_env_if_present(key: str, value: Any) -> None:
    if value is None:
        return
    text = str(value).strip()
    if text:
        os.environ[key] = text


def apply_runtime_secrets(secrets: Optional[Mapping[str, Any]] = None) -> None:
    """
    把 Streamlit secrets / 外部映射写入 os.environ，
    随后 clear get_settings 缓存，确保 DATABASE_URL 等立即生效。
    """
    if not secrets:
        return

    mapping = {
        "DATABASE_URL": ("DATABASE_URL", "database_url"),
        "DASHSCOPE_API_KEY": ("DASHSCOPE_API_KEY", "dashscope_api_key"),
        "EMBEDDING_MODEL": ("EMBEDDING_MODEL", "embedding_model"),
        "EMBEDDING_DIM": ("EMBEDDING_DIM", "embedding_dim"),
        "LLM_MODEL": ("LLM_MODEL", "llm_model"),
        "RAG_TOP_K": ("RAG_TOP_K", "rag_top_k"),
    }
    for env_key, aliases in mapping.items():
        value = None
        for alias in aliases:
            if alias in secrets:
                value = secrets[alias]
                break
        _set_env_if_present(env_key, value)

    get_settings.cache_clear()


@lru_cache
def get_settings() -> Settings:
    # 无本地 .env 时不报错；云端只靠环境变量 / Secrets
    return Settings()


def reload_settings() -> Settings:
    get_settings.cache_clear()
    return get_settings()
