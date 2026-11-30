"""Application settings: st.secrets → OS env → local .env."""

from __future__ import annotations

import logging
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Optional

from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"

_SECRET_ALIASES = {
    "DATABASE_URL": ("DATABASE_URL", "database_url"),
    "DASHSCOPE_API_KEY": ("DASHSCOPE_API_KEY", "dashscope_api_key"),
    "EMBEDDING_MODEL": ("EMBEDDING_MODEL", "embedding_model"),
    "EMBEDDING_DIM": ("EMBEDDING_DIM", "embedding_dim"),
    "LLM_MODEL": ("LLM_MODEL", "llm_model"),
    "RAG_TOP_K": ("RAG_TOP_K", "rag_top_k"),
}


class Settings(BaseSettings):
    """
    优先级（高 → 低）：
      1. st.secrets（由 apply_runtime_secrets / resolve_* 写入 env）
      2. 进程环境变量
      3. 本地 .env
      4. 代码默认值
    """

    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE) if ENV_FILE.exists() else None,
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
        case_sensitive=False,
    )

    database_url: str = ""
    dashscope_api_key: str = ""
    embedding_model: str = "qwen3.7-text-embedding-flash"
    embedding_dim: int = 1024
    llm_model: str = "qwen-plus"
    rag_top_k: int = 3

    raw_pdfs_dir: Path = PROJECT_ROOT / "data" / "raw_pdfs"
    chunk_size: int = 500
    chunk_overlap: int = 50
    embedding_batch_size: int = 10


class ConfigError(ValueError):
    """配置错误（给前端/日志看的明确提示）。"""


def _clean_str(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    # 去掉 TOML / 复制时多余引号
    if (text.startswith('"') and text.endswith('"')) or (
        text.startswith("'") and text.endswith("'")
    ):
        text = text[1:-1].strip()
    return text


def secret_get(secrets: Optional[Mapping[str, Any]], *keys: str) -> str:
    """从 st.secrets / dict 安全取值。"""
    if not secrets:
        return ""
    for key in keys:
        try:
            if key in secrets:
                val = _clean_str(secrets[key])
                if val:
                    return val
        except Exception:
            continue
        # 兼容 secrets.get
        try:
            getter = getattr(secrets, "get", None)
            if callable(getter):
                val = _clean_str(getter(key))
                if val:
                    return val
        except Exception:
            continue
    return ""


def normalize_database_url(url: str) -> str:
    """规范化连接串：去空白/引号，补上 +psycopg2，Supabase 自动加 sslmode。"""
    url = _clean_str(url)
    if not url:
        return ""
    # 占位符未替换
    if "[YOUR-DATABASE-PASSWORD]" in url or "YOUR-PASSWORD" in url.upper():
        raise ConfigError(
            "DATABASE_URL 仍包含密码占位符 [YOUR-DATABASE-PASSWORD]，"
            "请在 Streamlit Secrets 或 .env 中填入真实密码。"
        )
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://") :]
    if url.startswith("postgresql://") and "+psycopg2" not in url:
        url = "postgresql+psycopg2://" + url[len("postgresql://") :]
    # Supabase 强制 SSL；缺 sslmode 时补上
    if "supabase" in url.lower() and "sslmode=" not in url.lower():
        url = url + ("&" if "?" in url else "?") + "sslmode=require"
    return url


def explain_db_connection_error(exc: BaseException) -> str:
    """把常见 Supabase / 网络错误翻译成可操作的中文提示。"""
    msg = str(exc)
    lower = msg.lower()
    masked = ""
    try:
        masked = mask_database_url(_clean_str(os.getenv("DATABASE_URL")))
    except Exception:
        masked = ""

    if "tenant/user" in lower and "not found" in lower:
        return (
            "Supabase 连接池报错：项目引用（project ref）不存在或已暂停/删除。\n"
            "请到 Supabase → Project Settings → Database 重新复制连接串，"
            "更新 Streamlit Secrets 的 DATABASE_URL 后重启应用。\n"
            "推荐使用 Direct connection（端口 5432，用户名 postgres）：\n"
            'DATABASE_URL = "postgresql+psycopg2://postgres:密码@db.<project-ref>.supabase.co:5432/postgres"\n'
            f"当前连接预览: {masked or '(未知)'}"
        )
    if "could not translate host name" in lower or "name or service not known" in lower:
        return (
            "数据库主机名无法解析（DNS NXDOMAIN）。\n"
            "说明 .env / Secrets 里的 Supabase 项目已删除或 project-ref 写错。\n"
            "请新建/打开正确项目，复制 Database → Connection string → URI，"
            "写入 Streamlit Secrets 与本地 .env，然后 Redeploy。\n"
            f"当前连接预览: {masked or '(未知)'}"
        )
    if "password authentication failed" in lower:
        return (
            "数据库密码错误。请在 Supabase Database Settings 重置密码后，"
            "同步更新 Streamlit Secrets 与 .env 中的 DATABASE_URL。\n"
            "若密码含 @ # % 等特殊字符，需先做 URL 编码。"
        )
    if "ssl" in lower and "supabase" in (masked or "").lower():
        return (
            f"SSL 相关连接失败。请确认 DATABASE_URL 含 sslmode=require。\n原错误: {exc}"
        )
    return f"{exc}"


def validate_database_url(url: str) -> str:
    """校验 URL；无效时抛出带说明的 ConfigError。"""
    url = normalize_database_url(url)
    if not url:
        raise ConfigError(
            "DATABASE_URL 为空。请在 Streamlit → Settings → Secrets 中配置，例如：\n"
            'DATABASE_URL = "postgresql+psycopg2://postgres:密码@db.xxx.supabase.co:5432/postgres"\n'
            "本地开发则可写入项目根目录 .env。"
        )
    if not re.match(r"^postgresql(\+psycopg2)?://.+", url):
        raise ConfigError(
            f"DATABASE_URL 格式无效（应以 postgresql:// 或 postgresql+psycopg2:// 开头）。\n"
            f"当前值预览: {mask_database_url(url)}"
        )
    # 粗检：至少要有 host
    try:
        after = url.split("://", 1)[1]
        if "@" not in after or "/" not in after.split("@", 1)[1]:
            raise ConfigError(
                f"DATABASE_URL 缺少主机或数据库名。当前值预览: {mask_database_url(url)}"
            )
    except ConfigError:
        raise
    except Exception as exc:
        raise ConfigError(f"DATABASE_URL 无法解析: {exc}") from exc
    return url


def mask_database_url(url: str) -> str:
    """日志里隐藏密码。"""
    return re.sub(r":([^:@/]+)@", r":***@", url or "")


def resolve_database_url(secrets: Optional[Mapping[str, Any]] = None) -> str:
    """
    解析 DATABASE_URL，优先级：
      1) st.secrets['DATABASE_URL']
      2) 环境变量 DATABASE_URL
      3) Settings / .env 中的 database_url
    """
    # 1) secrets
    from_secrets = secret_get(secrets, "DATABASE_URL", "database_url")
    if from_secrets:
        logger.info("DATABASE_URL 来源: st.secrets")
        return validate_database_url(from_secrets)

    # 2) env
    from_env = _clean_str(os.getenv("DATABASE_URL"))
    if from_env:
        logger.info("DATABASE_URL 来源: 环境变量")
        return validate_database_url(from_env)

    # 3) settings / .env
    settings = get_settings()
    from_settings = _clean_str(settings.database_url)
    if from_settings:
        logger.info("DATABASE_URL 来源: .env / Settings")
        return validate_database_url(from_settings)

    raise ConfigError(
        "未找到有效的 DATABASE_URL。\n"
        "请按优先级配置其一：\n"
        "  1) Streamlit Secrets: DATABASE_URL = \"postgresql+psycopg2://...\"\n"
        "  2) 环境变量 DATABASE_URL\n"
        "  3) 本地 .env 文件"
    )


def resolve_dashscope_api_key(secrets: Optional[Mapping[str, Any]] = None) -> str:
    """优先 st.secrets，其次环境变量 / Settings。"""
    key = secret_get(secrets, "DASHSCOPE_API_KEY", "dashscope_api_key")
    if key:
        return key
    key = _clean_str(os.getenv("DASHSCOPE_API_KEY"))
    if key:
        return key
    return _clean_str(get_settings().dashscope_api_key)


def apply_runtime_secrets(secrets: Optional[Mapping[str, Any]] = None) -> None:
    """把 secrets 写入 os.environ，并清空 settings 缓存。"""
    if not secrets:
        return

    for env_key, aliases in _SECRET_ALIASES.items():
        value = secret_get(secrets, *aliases)
        if value:
            os.environ[env_key] = value

    # 规范化 DATABASE_URL（若存在）
    raw = _clean_str(os.getenv("DATABASE_URL"))
    if raw:
        try:
            os.environ["DATABASE_URL"] = normalize_database_url(raw)
        except ConfigError as exc:
            logger.error("%s", exc)

    get_settings.cache_clear()


@lru_cache
def get_settings() -> Settings:
    return Settings()


def reload_settings() -> Settings:
    get_settings.cache_clear()
    return get_settings()
