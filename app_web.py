"""
证券公告 RAG 问答 — Streamlit 前端
功能：登录页 + 四端切换（核心端 / 盘后速查 / 桌面速查 / 管理端）

Usage:
    streamlit run app_web.py
"""

from __future__ import annotations

import os
import re
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Optional

import streamlit as st
from dotenv import load_dotenv
from sqlalchemy import text

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

from app.core.auth import authenticate, load_users, session_token
from app.core.config import (
    ConfigError,
    apply_runtime_secrets,
    explain_db_connection_error,
    get_settings,
    mask_database_url,
    reload_settings,
    resolve_dashscope_api_key,
    resolve_database_url,
    secret_get,
)
from app.core.db import SessionLocal, reset_engine
from app.core.qa_engine import QAEngine, QAResult
from app.models.database import Document, DocumentStatus
from app.services.parser import find_original_documents, supersede_original_documents


# ---------------------------------------------------------------------------
# Secrets bootstrap
# ---------------------------------------------------------------------------
def _is_missing_secrets_error(exc: BaseException) -> bool:
    msg = str(exc)
    needles = ("未找到密钥", "No secrets found", "secrets.toml", "SecretNotFound", "SecretsError")
    return any(n in msg for n in needles) or exc.__class__.__name__ in {
        "StreamlitSecretNotFoundError",
        "SecretsError",
    }


def _get_st_secrets():
    try:
        secrets = st.secrets
        _ = secrets.to_dict() if hasattr(secrets, "to_dict") else list(secrets.keys())
        return secrets
    except Exception as exc:
        if _is_missing_secrets_error(exc):
            return None
        return None


def _bootstrap_streamlit_secrets() -> Optional[str]:
    secrets = _get_st_secrets()
    if secrets is None:
        try:
            reload_settings()
            _ = resolve_database_url(None)
            return None
        except ConfigError as exc:
            return str(exc)
        except Exception as exc:
            return f"读取本地配置失败: {exc}"

    try:
        apply_runtime_secrets(secrets)
        if secret_get(secrets, "DATABASE_URL", "database_url"):
            os.environ["DATABASE_URL"] = resolve_database_url(secrets)
        else:
            os.environ["DATABASE_URL"] = resolve_database_url(None)
        api_key = resolve_dashscope_api_key(secrets)
        if api_key:
            os.environ["DASHSCOPE_API_KEY"] = api_key
        # 登录账号也可写在 Secrets
        for key in ("APP_USERS", "AUTH_USERNAME", "AUTH_PASSWORD"):
            val = secret_get(secrets, key, key.lower())
            if val:
                os.environ[key] = val
        reset_engine()
        reload_settings()
        return None
    except ConfigError as exc:
        return str(exc)
    except Exception as exc:
        if _is_missing_secrets_error(exc):
            try:
                reload_settings()
                _ = resolve_database_url(None)
                return None
            except ConfigError as cfg_exc:
                return str(cfg_exc)
        return f"读取 Streamlit Secrets 失败: {exc}"


_bootstrap_error = _bootstrap_streamlit_secrets()

SOURCE_PATTERN = re.compile(
    r"【来源】\s*(.+?)（(?:第)?(\d+|未知)?页?）|"
    r"【来源】\s*(.+?)(?:（结构化财务数据）)?(?=\s|$)"
)

NAV_ITEMS = ["核心端-投研阅读器", "盘后速查", "桌面速查", "管理端"]


# ---------------------------------------------------------------------------
# Page config & CSS
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="证券公告智能问答",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;700&family=Noto+Sans+SC:wght@400;500;700&display=swap');

html, body, [class*="css"] {
  font-family: "Noto Sans SC", "DM Sans", sans-serif;
}
.stApp {
  background:
    radial-gradient(1200px 600px at 10% -10%, #dbeafe 0%, transparent 55%),
    radial-gradient(900px 500px at 100% 0%, #fef3c7 0%, transparent 50%),
    linear-gradient(180deg, #f8fafc 0%, #eef2ff 100%);
}
section[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
}
section[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
section[data-testid="stSidebar"] .stRadio label { font-weight: 500; }
.nav-brand {
  font-size: 1.15rem; font-weight: 700; letter-spacing: 0.02em;
  color: #f8fafc !important; margin-bottom: 0.2rem;
}
.nav-hint { font-size: 0.8rem; color: #94a3b8 !important; margin-bottom: 0.8rem; }
.meta-chip {
  display: inline-block; margin: 0.15rem 0.25rem 0.15rem 0;
  padding: 0.2rem 0.55rem; border-radius: 999px;
  background: #1e3a5f; color: #bfdbfe !important; font-size: 0.75rem;
}
.hero-title {
  font-size: 1.75rem; font-weight: 700; color: #0f172a; margin-bottom: 0.25rem;
}
.hero-sub { color: #64748b; margin-bottom: 1.2rem; }
.bubble-user, .bubble-assistant {
  padding: 0.9rem 1.1rem; border-radius: 14px; margin: 0.55rem 0;
  line-height: 1.55; box-shadow: 0 1px 2px rgba(15,23,42,0.06);
}
.bubble-user {
  background: #1d4ed8; color: #fff; margin-left: 18%;
}
.bubble-assistant {
  background: #ffffff; color: #0f172a; margin-right: 12%;
  border: 1px solid #e2e8f0;
}
.source-pill {
  display: inline-block; margin: 0.2rem 0.35rem 0.2rem 0;
  padding: 0.25rem 0.65rem; border-radius: 999px;
  background: #ecfdf5; color: #065f46; border: 1px solid #a7f3d0;
  font-size: 0.85rem;
}
.chunk-card, .fact-row, .metric-card, .stat-card {
  background: #fff; border: 1px solid #e2e8f0; border-radius: 12px;
  padding: 0.85rem 1rem; margin: 0.4rem 0;
}
.chunk-card h4 { margin: 0 0 0.35rem 0; font-size: 0.95rem; }
.chunk-card .meta, .metric-card .sub, .stat-card .l { color: #64748b; font-size: 0.8rem; }
.chunk-card .body { white-space: pre-wrap; font-size: 0.88rem; color: #334155; }
.metric-card .label { font-size: 0.85rem; color: #475569; }
.metric-card .value { font-size: 1.35rem; font-weight: 700; color: #0f172a; margin: 0.25rem 0; }
.metric-card.corrected { border-color: #f59e0b; background: #fffbeb; }
.stat-card .n { font-size: 1.5rem; font-weight: 700; color: #1d4ed8; }
.login-wrap {
  max-width: 420px; margin: 6vh auto 0; padding: 2rem 1.75rem;
  background: rgba(255,255,255,0.92); border: 1px solid #e2e8f0;
  border-radius: 18px; box-shadow: 0 20px 50px rgba(15,23,42,0.08);
}
.login-brand {
  font-size: 1.6rem; font-weight: 700; color: #0f172a; text-align: center;
}
.login-sub {
  text-align: center; color: #64748b; margin: 0.35rem 0 1.4rem; font-size: 0.92rem;
}
.quick-wrap {
  background: #fff; border: 1px solid #e2e8f0; border-radius: 14px;
  padding: 1.2rem; max-width: 720px;
}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Auth helpers
# ---------------------------------------------------------------------------
def _ensure_session_keys() -> None:
    defaults = {
        "authenticated": False,
        "user_name": "",
        "user_label": "",
        "auth_token": "",
        "messages": [],
        "nav_page": NAV_ITEMS[0],
        "login_error": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def do_logout() -> None:
    st.session_state.authenticated = False
    st.session_state.user_name = ""
    st.session_state.user_label = ""
    st.session_state.auth_token = ""
    st.session_state.messages = []
    st.session_state.login_error = ""


def render_login_page() -> None:
    st.markdown(
        """
        <div class="login-wrap">
          <div class="login-brand">Securities RAG</div>
          <div class="login-sub">证券公告智能问答系统 · 请先登录</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.form("login_form", clear_on_submit=False):
        username = st.text_input("账号", placeholder="请输入账号")
        password = st.text_input("密码", type="password", placeholder="请输入密码")
        submitted = st.form_submit_button("登录", type="primary", use_container_width=True)

    if submitted:
        user = authenticate(username, password)
        if user:
            st.session_state.authenticated = True
            st.session_state.user_name = user.username
            st.session_state.user_label = user.label
            st.session_state.auth_token = session_token(user.username)
            st.session_state.login_error = ""
            st.rerun()
        else:
            st.session_state.login_error = "账号或密码错误"

    if st.session_state.login_error:
        st.error(st.session_state.login_error)

    with st.expander("演示账号（可在 Secrets / .env 覆盖）", expanded=False):
        for u in load_users():
            st.caption(f"账号 `{u.username}` / 密码 `{u.password}` · {u.label}")


# ---------------------------------------------------------------------------
# QA helpers
# ---------------------------------------------------------------------------
def extract_sources(answer: str) -> list[str]:
    found: list[str] = []
    for m in SOURCE_PATTERN.finditer(answer or ""):
        title = (m.group(1) or m.group(3) or "").strip()
        page = m.group(2)
        if not title:
            continue
        if page:
            found.append(f"{title}（第{page}页）")
        else:
            found.append(title)
    # unique keep order
    seen = set()
    out = []
    for s in found:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def answer_without_source_lines(answer: str) -> str:
    lines = []
    for line in (answer or "").splitlines():
        if line.strip().startswith("【来源】"):
            continue
        lines.append(line)
    return "\n".join(lines).strip()


def render_bubble(role: str, content: str) -> None:
    cls = "bubble-user" if role == "user" else "bubble-assistant"
    label = "你" if role == "user" else "智能助手"
    safe = (
        (content or "")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("\n", "<br/>")
    )
    st.markdown(
        f'<div class="{cls}"><strong>{label}</strong><br/>{safe}</div>',
        unsafe_allow_html=True,
    )


def render_sources(sources: list[str]) -> None:
    if not sources:
        return
    pills = " ".join(f'<span class="source-pill">【来源】{s}</span>' for s in sources)
    st.markdown(pills, unsafe_allow_html=True)


def render_structured_facts(result: QAResult) -> None:
    facts = result.structured_facts or []
    if not facts:
        return
    st.markdown("**结构化财务命中**")
    for fact in facts[:8]:
        val = fact.metric_value_raw or fact.metric_value or "N/A"
        unit = fact.unit or ""
        st.markdown(
            f"""
            <div class="fact-row">
              <strong>{fact.metric_name}</strong>
              = {val}{unit}
              · 报告期 {fact.report_period}
              · {fact.document_title}
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_chunks(result: QAResult) -> None:
    contexts = result.contexts or []
    if not contexts:
        return
    st.markdown("**检索到的原文切片**")
    for i, ctx in enumerate(contexts, start=1):
        page = f"第{ctx.page_number}页" if ctx.page_number else "页码未知"
        pub = ctx.publish_date.isoformat() if ctx.publish_date else "发布日未知"
        period = ctx.report_period or "-"
        safe_body = (
            ctx.content.strip()
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
        )
        st.markdown(
            f"""
            <div class="chunk-card">
              <h4>切片 {i} · {ctx.document_title}</h4>
              <div class="meta">{page} · 发布 {pub} · 报告期 {period} · 距离 {ctx.distance:.4f}</div>
              <div class="body">{safe_body}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


@st.cache_resource(show_spinner=False)
def get_engine_session():
    err = _bootstrap_streamlit_secrets()
    if err:
        raise ConfigError(err)
    return get_settings()


def open_db_session():
    secrets = _get_st_secrets()
    db_url = resolve_database_url(secrets)
    os.environ["DATABASE_URL"] = db_url
    return SessionLocal(secrets=secrets)


def ask_question(question: str) -> QAResult:
    secrets = _get_st_secrets()
    settings = get_engine_session()
    api_key = resolve_dashscope_api_key(secrets)
    if not api_key:
        raise ConfigError(
            "未找到 DASHSCOPE_API_KEY。请在 Streamlit Secrets / .env 中配置。"
        )
    settings.dashscope_api_key = api_key
    db_url = resolve_database_url(secrets)
    os.environ["DATABASE_URL"] = db_url
    try:
        session = SessionLocal(secrets=secrets)
    except Exception as exc:
        raise ConfigError(
            f"数据库连接失败: {exc}\n"
            f"DATABASE_URL 预览: {mask_database_url(os.getenv('DATABASE_URL', ''))}"
        ) from exc
    try:
        return QAEngine(session=session, settings=settings).ask(question)
    finally:
        session.close()


def _handle_qa_result(question: str, *, compact: bool = False) -> None:
    with st.spinner("正在检索公告并生成回答…"):
        try:
            result = ask_question(question)
            sources = extract_sources(result.answer)
            display_answer = answer_without_source_lines(result.answer)

            facts_payload = [
                {
                    "metric_name": f.metric_name,
                    "value": f.metric_value_raw or f.metric_value or "N/A",
                    "unit": f.unit or "",
                    "report_period": f.report_period,
                    "document_title": f.document_title,
                }
                for f in (result.structured_facts or [])[:8]
            ]
            chunks_payload = []
            for ctx in result.contexts or []:
                page = f"第{ctx.page_number}页" if ctx.page_number else "页码未知"
                pub = ctx.publish_date.isoformat() if ctx.publish_date else "发布日未知"
                period = ctx.report_period or "-"
                safe_body = (
                    ctx.content.strip()
                    .replace("&", "&amp;")
                    .replace("<", "&lt;")
                    .replace(">", "&gt;")
                )
                chunks_payload.append(
                    {
                        "title": ctx.document_title,
                        "meta": f"{page} · 发布 {pub} · 报告期 {period} · 距离 {ctx.distance:.4f}",
                        "content": safe_body,
                    }
                )

            if not compact:
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": result.answer,
                        "display_answer": display_answer,
                        "sources": sources,
                        "facts": facts_payload,
                        "chunks": chunks_payload,
                        "time_filter": (
                            result.time_filter.describe() if result.time_filter else None
                        ),
                    }
                )
                render_bubble("assistant", display_answer)
                render_sources(sources)
                with st.expander("查看检索依据（结构化数据 / 原文切片）", expanded=True):
                    render_structured_facts(result)
                    render_chunks(result)
                    if result.time_filter:
                        st.caption(f"时间过滤：{result.time_filter.describe()}")
            else:
                st.markdown("#### 速查结果")
                render_bubble("assistant", display_answer)
                render_sources(sources)

        except ConfigError as exc:
            err = f"配置错误：{exc}"
            if not compact:
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": err,
                        "display_answer": err,
                        "sources": [],
                        "facts": [],
                        "chunks": [],
                    }
                )
            render_bubble("assistant", err)
            st.error(err)
        except Exception as exc:
            detail = explain_db_connection_error(exc)
            err = f"问答失败：{detail}"
            if not compact:
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": err,
                        "display_answer": err,
                        "sources": [],
                        "facts": [],
                        "chunks": [],
                    }
                )
            render_bubble("assistant", err)
            st.error(err)


# ---------------------------------------------------------------------------
# Data fetchers
# ---------------------------------------------------------------------------
def fetch_latest_financial_cards(limit: int = 8) -> list[dict[str, Any]]:
    session = open_db_session()
    try:
        rows = session.execute(
            text(
                """
                SELECT DISTINCT ON (f.metric_name)
                  f.metric_name, f.metric_value, f.metric_value_raw, f.unit,
                  f.report_period, f.extra_metadata,
                  d.title AS document_title, d.status::text AS doc_status
                FROM financial_data f
                JOIN documents d ON d.id = f.document_id
                WHERE d.status <> 'superseded'
                  AND length(f.metric_name) <= 40
                  AND (
                    f.metric_name ILIKE '%净利润%'
                    OR f.metric_name ILIKE '%营业收入%'
                    OR f.metric_name ILIKE '%营业总收入%'
                    OR f.metric_name ILIKE '%资产总计%'
                    OR f.metric_name ILIKE '%每股收益%'
                    OR f.metric_name ILIKE '%净资产收益率%'
                    OR f.metric_name ILIKE '%利润总额%'
                    OR f.metric_name ILIKE '%营业利润%'
                  )
                ORDER BY
                  f.metric_name,
                  CASE d.status::text WHEN 'corrected' THEN 0 ELSE 1 END,
                  f.id DESC
                LIMIT :limit
                """
            ),
            {"limit": limit},
        ).mappings().all()
        return [dict(r) for r in rows]
    finally:
        session.close()


def fetch_ingest_stats() -> dict[str, Any]:
    session = open_db_session()
    try:
        today = date.today()
        day_rows = session.execute(
            text(
                """
                SELECT created_at::date AS d, count(*) AS n
                FROM documents
                WHERE created_at::date >= :since
                GROUP BY created_at::date
                ORDER BY d DESC
                """
            ),
            {"since": today - timedelta(days=13)},
        ).mappings().all()
        status_rows = session.execute(
            text(
                """
                SELECT status::text AS status, count(*) AS n
                FROM documents GROUP BY status ORDER BY status
                """
            )
        ).mappings().all()
        totals = session.execute(
            text(
                """
                SELECT
                  (SELECT count(*) FROM documents) AS docs,
                  (SELECT count(*) FROM financial_data) AS metrics,
                  (SELECT count(*) FROM document_chunks) AS chunks,
                  (SELECT count(*) FROM documents WHERE status = 'corrected') AS corrections,
                  (SELECT count(*) FROM documents WHERE status = 'superseded') AS superseded
                """
            )
        ).mappings().one()
        return {
            "daily": [dict(r) for r in day_rows],
            "status": [dict(r) for r in status_rows],
            "totals": dict(totals),
        }
    finally:
        session.close()


def fetch_correction_chain() -> list[dict[str, Any]]:
    session = open_db_session()
    try:
        rows = session.execute(
            text(
                """
                SELECT
                  c.id AS correction_id, c.title AS correction_title,
                  c.report_period, c.original_doc_id,
                  o.title AS original_title, o.status::text AS original_status
                FROM documents c
                LEFT JOIN documents o ON o.id = c.original_doc_id
                WHERE c.status = 'corrected'
                ORDER BY c.id DESC
                """
            )
        ).mappings().all()
        return [dict(r) for r in rows]
    finally:
        session.close()


def refresh_correction_links() -> str:
    session = open_db_session()
    try:
        corrections = (
            session.query(Document)
            .filter(Document.status == DocumentStatus.CORRECTED)
            .order_by(Document.id.asc())
            .all()
        )
        linked = 0
        superseded = 0
        for corr in corrections:
            originals = find_original_documents(
                session, corr.company_id, corr.report_period
            )
            if not originals and corr.report_period:
                originals = (
                    session.query(Document)
                    .filter(Document.company_id == corr.company_id)
                    .filter(Document.report_period == corr.report_period)
                    .filter(Document.id != corr.id)
                    .filter(~Document.title.contains("更正"))
                    .all()
                )
            ids = supersede_original_documents(session, corr, originals)
            if corr.original_doc_id:
                linked += 1
            superseded += len(ids)
        session.commit()
        return f"已刷新 {len(corrections)} 条更正公告：关联 {linked}，标记失效 {superseded}。"
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def render_research_reader(settings, settings_error: Optional[str]) -> None:
    st.markdown('<div class="hero-title">核心端 · 投研阅读器</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-sub">完整问答、引用来源与检索切片，面向深度投研阅读。</div>',
        unsafe_allow_html=True,
    )
    if settings_error:
        st.error(f"数据库 / Secrets 配置有误：\n\n{settings_error}")
        return

    for msg in st.session_state.messages:
        render_bubble(
            msg["role"],
            msg["content"] if msg["role"] == "user" else msg.get("display_answer", msg["content"]),
        )
        if msg["role"] == "assistant":
            render_sources(msg.get("sources") or [])
            with st.expander("查看检索依据（结构化数据 / 原文切片）", expanded=False):
                facts = msg.get("facts") or []
                if facts:
                    st.markdown("**结构化财务命中**")
                    for fact in facts:
                        st.markdown(
                            f"""
                            <div class="fact-row">
                              <strong>{fact['metric_name']}</strong>
                              = {fact['value']}{fact.get('unit') or ''}
                              · 报告期 {fact['report_period']}
                              · {fact['document_title']}
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                chunks = msg.get("chunks") or []
                if chunks:
                    st.markdown("**检索到的原文切片**")
                    for i, c in enumerate(chunks, start=1):
                        st.markdown(
                            f"""
                            <div class="chunk-card">
                              <h4>切片 {i} · {c['title']}</h4>
                              <div class="meta">{c['meta']}</div>
                              <div class="body">{c['content']}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                if not facts and not chunks:
                    st.caption("无检索依据。")
                if msg.get("time_filter"):
                    st.caption(f"时间过滤：{msg['time_filter']}")

    pending = st.session_state.pop("_pending_question", None)
    question = st.chat_input("请输入关于贵州茅台公告的问题…") or pending
    if question and question.strip():
        q = question.strip()
        st.session_state.messages.append({"role": "user", "content": q})
        render_bubble("user", q)
        _handle_qa_result(q, compact=False)


def render_after_hours_quick(settings_error: Optional[str]) -> None:
    st.markdown('<div class="hero-title">盘后速查</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-sub">极简一问一答，适合收盘后快速核对数字。</div>',
        unsafe_allow_html=True,
    )
    if settings_error:
        st.error(settings_error)
        return
    st.markdown('<div class="quick-wrap">', unsafe_allow_html=True)
    q = st.text_input(
        "速查问题",
        placeholder="例如：茅台最新净利润是多少？",
        label_visibility="collapsed",
        key="after_hours_q",
    )
    go = st.button("速查", type="primary")
    st.markdown("</div>", unsafe_allow_html=True)
    if go and q.strip():
        _handle_qa_result(q.strip(), compact=True)


def render_desktop_cards(settings_error: Optional[str]) -> None:
    st.markdown('<div class="hero-title">桌面速查</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-sub">关键财务指标卡片视图（优先展示更正后数值）。</div>',
        unsafe_allow_html=True,
    )
    if settings_error:
        st.error(settings_error)
        return
    try:
        cards = fetch_latest_financial_cards(limit=8)
    except Exception as exc:
        st.error(f"加载财务卡片失败：{exc}")
        return
    if not cards:
        st.info("暂无财务数据，请先运行 `python scripts/run_parser.py` 入库。")
        return
    cols = st.columns(2)
    for i, card in enumerate(cards):
        meta = card.get("extra_metadata") or {}
        if not isinstance(meta, dict):
            meta = {}
        is_corr = card.get("doc_status") == "corrected" or meta.get("is_correction")
        val = card.get("metric_value_raw") or card.get("metric_value") or "N/A"
        unit = card.get("unit") or ""
        prev = meta.get("previous_value_raw")
        cls = "metric-card corrected" if is_corr else "metric-card"
        sub = f"报告期 {card.get('report_period') or '-'} · {card.get('document_title') or ''}"
        if is_corr and prev:
            sub += f" · 原值 {prev}{meta.get('previous_unit') or unit}"
        with cols[i % 2]:
            st.markdown(
                f"""
                <div class="{cls}">
                  <div class="label">{card.get('metric_name')}</div>
                  <div class="value">{val}{unit}</div>
                  <div class="sub">{sub}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown("<div style='height:0.7rem'></div>", unsafe_allow_html=True)


def render_admin(settings_error: Optional[str]) -> None:
    st.markdown('<div class="hero-title">管理端</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">入库监控与更正链管理。</div>', unsafe_allow_html=True)
    if settings_error:
        st.error(settings_error)
        return
    try:
        stats = fetch_ingest_stats()
        chain = fetch_correction_chain()
    except Exception as exc:
        st.error(f"加载管理数据失败：{exc}")
        return

    totals = stats["totals"]
    c1, c2, c3, c4, c5 = st.columns(5)
    for col, label, key in [
        (c1, "公告总数", "docs"),
        (c2, "财务指标", "metrics"),
        (c3, "文本切片", "chunks"),
        (c4, "更正公告", "corrections"),
        (c5, "已失效原文", "superseded"),
    ]:
        with col:
            st.markdown(
                f"""
                <div class="stat-card">
                  <div class="n">{totals.get(key, 0)}</div>
                  <div class="l">{label}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("#### 近 14 日入库数量")
    daily = stats["daily"]
    if daily:
        st.dataframe(
            [{"日期": str(r["d"]), "入库公告数": int(r["n"])} for r in daily],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.caption("近 14 日暂无入库记录。")

    st.markdown("#### 文档状态分布")
    status_map = {r["status"]: int(r["n"]) for r in stats["status"]}
    st.write(
        {
            "original（原始）": status_map.get("original", 0),
            "corrected（更正）": status_map.get("corrected", 0),
            "superseded（已失效）": status_map.get("superseded", 0),
        }
    )

    st.markdown("#### 更正链管理")
    col_a, col_b = st.columns([1, 2])
    with col_a:
        if st.button("刷新更正链关联", type="primary", use_container_width=True):
            try:
                st.success(refresh_correction_links())
                st.rerun()
            except Exception as exc:
                st.error(f"刷新失败：{exc}")
        if st.button("清空对话缓存", use_container_width=True):
            st.session_state.messages = []
            st.success("已清空投研阅读器对话。")
    with col_b:
        st.caption(
            "「刷新更正链关联」会扫描 status=corrected 的公告，"
            "按报告期重新挂接原公告并标记为 superseded。"
        )

    if chain:
        st.dataframe(
            [
                {
                    "更正公告ID": r["correction_id"],
                    "更正标题": r["correction_title"],
                    "报告期": r["report_period"],
                    "原公告ID": r["original_doc_id"],
                    "原公告标题": r["original_title"],
                    "原状态": r["original_status"],
                }
                for r in chain
            ],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("暂无更正链记录。入库更正公告后将显示在这里。")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
_ensure_session_keys()

if not st.session_state.authenticated:
    render_login_page()
    st.stop()

settings = None
settings_error = _bootstrap_error
try:
    settings = get_engine_session()
except ConfigError as exc:
    settings_error = str(exc)
except Exception as exc:
    settings_error = f"加载配置失败: {exc}"

with st.sidebar:
    st.markdown('<div class="nav-brand">Securities RAG</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="nav-hint">已登录：{st.session_state.user_label}</div>',
        unsafe_allow_html=True,
    )
    page = st.radio(
        "功能菜单",
        NAV_ITEMS,
        index=NAV_ITEMS.index(st.session_state.nav_page)
        if st.session_state.nav_page in NAV_ITEMS
        else 0,
        label_visibility="collapsed",
    )
    st.session_state.nav_page = page

    st.markdown("---")
    st.markdown("### 系统状态")
    if settings is not None:
        st.markdown(
            f"""
            <span class="meta-chip">Embedding · {settings.embedding_model}</span>
            <span class="meta-chip">LLM · {settings.llm_model}</span>
            <span class="meta-chip">Top-K · {settings.rag_top_k}</span>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.warning("配置未就绪")

    if page == "核心端-投研阅读器":
        st.markdown("---")
        st.markdown("**试试这样问**")
        for ex in [
            "茅台最新净利润是多少？",
            "茅台2026年第三季度净利润是多少？",
            "茅台在火星设立了几家分公司？",
        ]:
            if st.button(ex, use_container_width=True, key=f"ex_{ex}"):
                st.session_state._pending_question = ex
                st.rerun()
        if st.button("清空对话", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    st.markdown("---")
    if st.button("退出登录", use_container_width=True):
        do_logout()
        st.rerun()

if page == "核心端-投研阅读器":
    render_research_reader(settings, settings_error)
elif page == "盘后速查":
    render_after_hours_quick(settings_error)
elif page == "桌面速查":
    render_desktop_cards(settings_error)
elif page == "管理端":
    render_admin(settings_error)
