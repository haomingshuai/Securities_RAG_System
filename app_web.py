"""
证券公告 RAG 问答 — Streamlit 前端

Usage (from project root):
    pip install streamlit
    streamlit run app_web.py
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Optional

import streamlit as st
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# 本地开发：先读 .env；云端会被 Secrets / 环境变量覆盖
load_dotenv(PROJECT_ROOT / ".env")

from app.core.config import (
    ConfigError,
    apply_runtime_secrets,
    get_settings,
    mask_database_url,
    reload_settings,
    resolve_dashscope_api_key,
    resolve_database_url,
)
from app.core.db import SessionLocal, reset_engine
from app.core.qa_engine import QAEngine, QAResult


def _get_st_secrets():
    try:
        return st.secrets
    except Exception:
        return None


def _bootstrap_streamlit_secrets() -> Optional[str]:
    """
    优先从 st.secrets 注入配置。
    返回 None 表示成功；返回字符串表示错误信息（不要直接崩溃）。
    """
    secrets = _get_st_secrets()
    if secrets is None:
        return None

    try:
        apply_runtime_secrets(secrets)
        # 主动解析一次，尽早暴露配置问题
        url = resolve_database_url(secrets)
        os.environ["DATABASE_URL"] = url
        api_key = resolve_dashscope_api_key(secrets)
        if api_key:
            os.environ["DASHSCOPE_API_KEY"] = api_key
        reset_engine()
        reload_settings()
        return None
    except ConfigError as exc:
        return str(exc)
    except Exception as exc:
        return f"读取 Streamlit Secrets 失败: {exc}"


_bootstrap_error = _bootstrap_streamlit_secrets()

SOURCE_PATTERN = re.compile(
    r"【来源】\s*(.+?)（(?:第)?(\d+|未知)?页?）|"
    r"【来源】\s*(.+?)(?:（结构化财务数据）)?(?=\s|$)"
)


# ---------------------------------------------------------------------------
# Page / style
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="证券公告智能问答",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,400;0,9..40,500;0,9..40,700;1,9..40,400&family=Source+Serif+4:opsz,wght@8..60,600;8..60,700&display=swap');

html, body, [class*="css"]  {
  font-family: 'DM Sans', 'Segoe UI', sans-serif;
}

.stApp {
  background:
    radial-gradient(1200px 600px at 10% -10%, #d8e8ef 0%, transparent 55%),
    radial-gradient(900px 500px at 100% 0%, #f3e6d8 0%, transparent 50%),
    linear-gradient(180deg, #f7f4ef 0%, #eef2f4 100%);
}

/* Hide default footer */
footer { visibility: hidden; }

.hero-title {
  font-family: 'Source Serif 4', Georgia, serif;
  font-size: 2.1rem;
  font-weight: 700;
  color: #1a2b3c;
  letter-spacing: -0.02em;
  margin-bottom: 0.15rem;
}
.hero-sub {
  color: #5b6b7a;
  font-size: 0.98rem;
  margin-bottom: 1.2rem;
}

.chat-row { display: flex; margin: 0.85rem 0; }
.chat-row.user { justify-content: flex-end; }
.chat-row.assistant { justify-content: flex-start; }

.bubble {
  max-width: min(780px, 92%);
  padding: 0.95rem 1.15rem;
  border-radius: 18px;
  line-height: 1.65;
  font-size: 0.98rem;
  box-shadow: 0 8px 24px rgba(26, 43, 60, 0.06);
  white-space: pre-wrap;
  word-break: break-word;
}
.bubble.user {
  background: linear-gradient(135deg, #1f4b63 0%, #2f6f8f 100%);
  color: #f7fbff;
  border-bottom-right-radius: 6px;
}
.bubble.assistant {
  background: rgba(255, 255, 255, 0.92);
  color: #1a2b3c;
  border: 1px solid rgba(31, 75, 99, 0.08);
  border-bottom-left-radius: 6px;
}
.bubble .role {
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  opacity: 0.72;
  margin-bottom: 0.35rem;
}

.source-card {
  margin-top: 0.75rem;
  padding: 0.85rem 1rem;
  border-radius: 14px;
  background: linear-gradient(90deg, #fff7e8 0%, #fffdf8 100%);
  border-left: 4px solid #c9852c;
  color: #5a3d12;
  font-size: 0.92rem;
}
.source-card .label {
  font-weight: 700;
  color: #a86410;
  margin-right: 0.35rem;
}

.meta-chip {
  display: inline-block;
  margin: 0.15rem 0.35rem 0.15rem 0;
  padding: 0.2rem 0.55rem;
  border-radius: 999px;
  background: #e7eef3;
  color: #355066;
  font-size: 0.78rem;
  font-weight: 500;
}

.chunk-card {
  background: rgba(255,255,255,0.88);
  border: 1px solid rgba(26,43,60,0.08);
  border-radius: 14px;
  padding: 0.9rem 1rem;
  margin-bottom: 0.7rem;
}
.chunk-card h4 {
  margin: 0 0 0.35rem 0;
  font-size: 0.92rem;
  color: #1f4b63;
}
.chunk-card .meta {
  color: #6a7c8c;
  font-size: 0.78rem;
  margin-bottom: 0.45rem;
}
.chunk-card .body {
  color: #2c3a47;
  font-size: 0.88rem;
  line-height: 1.55;
  white-space: pre-wrap;
}

.fact-row {
  background: #eef7f2;
  border-left: 4px solid #2f7d5b;
  border-radius: 10px;
  padding: 0.55rem 0.8rem;
  margin-bottom: 0.45rem;
  font-size: 0.88rem;
  color: #1f4a38;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def extract_sources(answer: str) -> list[str]:
    """从回答中提取【来源】行，做高亮展示。"""
    sources: list[str] = []
    for line in (answer or "").splitlines():
        line = line.strip()
        if "【来源】" in line:
            sources.append(line)
    if sources:
        return sources
    # 兜底：同行内多处引用
    for m in re.finditer(r"【来源】[^。；;\n]+", answer or ""):
        sources.append(m.group(0).strip())
    return sources


def answer_without_source_lines(answer: str) -> str:
    lines = []
    for line in (answer or "").splitlines():
        if line.strip().startswith("【来源】"):
            continue
        lines.append(line)
    return "\n".join(lines).strip() or answer


def render_bubble(role: str, text: str) -> None:
    css_role = "user" if role == "user" else "assistant"
    label = "你" if role == "user" else "智能助手"
    # 简单转义，避免 HTML 注入
    safe = (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("\n", "<br>")
    )
    st.markdown(
        f"""
        <div class="chat-row {css_role}">
          <div class="bubble {css_role}">
            <div class="role">{label}</div>
            <div>{safe}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sources(sources: list[str]) -> None:
    if not sources:
        return
    for src in sources:
        safe = (
            src.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        )
        st.markdown(
            f"""
            <div class="source-card">
              <span class="label">引用来源</span>{safe}
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_structured_facts(result: QAResult) -> None:
    facts = result.structured_facts or []
    if not facts:
        return
    st.markdown("##### 结构化财务命中")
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
        st.caption("本次未检索到文本切片。")
        return
    st.markdown("##### 检索到的原文切片")
    for i, ctx in enumerate(contexts, start=1):
        page = f"第{ctx.page_number}页" if ctx.page_number else "页码未知"
        pub = ctx.publish_date.isoformat() if ctx.publish_date else "发布日未知"
        period = ctx.report_period or "-"
        preview = ctx.content.strip()
        st.markdown(
            f"""
            <div class="chunk-card">
              <h4>切片 {i} · {ctx.document_title}</h4>
              <div class="meta">{page} · 发布 {pub} · 报告期 {period} · 距离 {ctx.distance:.4f}</div>
              <div class="body">{preview.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


@st.cache_resource(show_spinner=False)
def get_engine_session():
    """进程级复用 settings；每次问答仍使用独立 DB session 更稳妥。"""
    err = _bootstrap_streamlit_secrets()
    if err:
        raise ConfigError(err)
    return get_settings()


def ask_question(question: str) -> QAResult:
    secrets = _get_st_secrets()
    settings = get_engine_session()

    api_key = resolve_dashscope_api_key(secrets)
    if not api_key:
        raise ConfigError(
            "未找到 DASHSCOPE_API_KEY。请在 Streamlit Secrets 中配置：\n"
            'DASHSCOPE_API_KEY = "sk-xxx"'
        )
    settings.dashscope_api_key = api_key

    # 建连前再校验一次 DATABASE_URL（优先 secrets）
    try:
        db_url = resolve_database_url(secrets)
        os.environ["DATABASE_URL"] = db_url
    except ConfigError:
        raise

    try:
        session = SessionLocal(secrets=secrets)
    except ConfigError:
        raise
    except Exception as exc:
        raise ConfigError(
            f"数据库连接失败: {exc}\n"
            f"DATABASE_URL 预览: {mask_database_url(os.getenv('DATABASE_URL', ''))}"
        ) from exc

    try:
        engine = QAEngine(session=session, settings=settings)
        return engine.ask(question)
    finally:
        session.close()


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []  # list[dict]


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
settings = None
settings_error = _bootstrap_error
try:
    settings = get_engine_session()
except ConfigError as exc:
    settings_error = str(exc)
except Exception as exc:
    settings_error = f"加载配置失败: {exc}"

with st.sidebar:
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
    st.markdown("---")
    st.markdown("**试试这样问**")
    examples = [
        "茅台最新净利润是多少？",
        "茅台2026年第三季度净利润是多少？",
        "茅台在火星设立了几家分公司？",
    ]
    for ex in examples:
        if st.button(ex, use_container_width=True):
            st.session_state._pending_question = ex

    st.markdown("---")
    if st.button("清空对话", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown('<div class="hero-title">证券公告智能问答</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-sub">基于公告向量检索 + 结构化财务数据 + 千问大模型，严格依据知识库作答并标注来源。</div>',
    unsafe_allow_html=True,
)

if settings_error:
    st.error(
        "数据库 / Secrets 配置有误，请先修复后再提问：\n\n"
        f"{settings_error}"
    )
    st.info(
        "Streamlit Secrets 示例（TOML）：\n\n"
        'DATABASE_URL = "postgresql+psycopg2://postgres:密码@db.xxx.supabase.co:5432/postgres"\n'
        'DASHSCOPE_API_KEY = "sk-xxx"'
    )


# ---------------------------------------------------------------------------
# History
# ---------------------------------------------------------------------------
for msg in st.session_state.messages:
    render_bubble(msg["role"], msg["content"] if msg["role"] == "user" else msg.get("display_answer", msg["content"]))
    if msg["role"] == "assistant":
        render_sources(msg.get("sources") or [])
        with st.expander("查看检索依据（结构化数据 / 原文切片）", expanded=False):
            # 用缓存的轻量字段渲染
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
            tf = msg.get("time_filter")
            if tf:
                st.caption(f"时间过滤：{tf}")


# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------
pending = st.session_state.pop("_pending_question", None)
question = st.chat_input("请输入关于贵州茅台公告的问题…") or pending

if question:
    question = question.strip()
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        render_bubble("user", question)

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

                assistant_msg = {
                    "role": "assistant",
                    "content": result.answer,
                    "display_answer": display_answer,
                    "sources": sources,
                    "facts": facts_payload,
                    "chunks": chunks_payload,
                    "time_filter": result.time_filter.describe() if result.time_filter else None,
                }
                st.session_state.messages.append(assistant_msg)

                render_bubble("assistant", display_answer)
                render_sources(sources)
                with st.expander("查看检索依据（结构化数据 / 原文切片）", expanded=True):
                    # 复用本次 result 直接渲染，避免等待 rerun
                    render_structured_facts(result)
                    render_chunks(result)
                    if result.time_filter:
                        st.caption(f"时间过滤：{result.time_filter.describe()}")

            except ConfigError as exc:
                err = f"配置错误：{exc}"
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
                err = f"问答失败：{exc}"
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
