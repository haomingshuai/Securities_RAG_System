"""
证券公告 RAG 问答 — Streamlit 前端
功能：登录页 + 四端切换（核心端 / 盘后速查 / 桌面速查 / 管理端）

Usage:
    streamlit run app_web.py
"""

from __future__ import annotations

import hmac
import json
import os
import re
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlencode

import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv
from sqlalchemy import text

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

from app.core.auth import ROLE_ADMIN, authenticate, load_users, session_token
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

NAV_BASE = ["核心端-投研阅读器", "盘后速查"]
NAV_ADMIN = "管理端"
DESKTOP_PROMPTS = [
    "茅台最新净利润是多少？",
    "茅台2026年第三季度营业收入？",
    "茅台三季报有哪些更正？",
    "茅台在火星设立了几家分公司？",
]


def nav_items_for_role(is_admin: bool) -> list[str]:
    items = list(NAV_BASE)
    if is_admin:
        items.append(NAV_ADMIN)
    return items


def _query_get(name: str, default: str = "") -> str:
    try:
        val = st.query_params.get(name, default)
    except Exception:
        return default
    if isinstance(val, (list, tuple)):
        return str(val[0] if val else default)
    return str(val or default)


def is_desktop_mode() -> bool:
    return _query_get("mode").strip().lower() == "desktop"


_DESKTOP_MODE = is_desktop_mode()


# ---------------------------------------------------------------------------
# Page config & CSS
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="桌面速查 · Securities RAG" if _DESKTOP_MODE else "Securities RAG · 证券公告智能问答",
    page_icon="◆",
    layout="centered" if _DESKTOP_MODE else "wide",
    initial_sidebar_state="collapsed" if _DESKTOP_MODE else "expanded",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Sora:wght@400;500;600;700&family=Noto+Sans+SC:wght@400;500;700&display=swap');

:root {
  --ink: #0b1220;
  --ink-soft: #152238;
  --panel: rgba(255,255,255,0.78);
  --line: rgba(15,23,42,0.08);
  --gold: #c4a35a;
  --gold-soft: #e8d5a3;
  --jade: #0f766e;
  --mist: #8b9bb4;
  --text: #132033;
}

html, body, [class*="css"] {
  font-family: "Sora", "Noto Sans SC", sans-serif;
}

.stApp {
  background-color: #0b1220;
  background-image:
    radial-gradient(ellipse 80% 55% at 15% -10%, rgba(196,163,90,0.22), transparent 55%),
    radial-gradient(ellipse 70% 50% at 95% 5%, rgba(15,118,110,0.18), transparent 50%),
    radial-gradient(ellipse 60% 40% at 50% 100%, rgba(37,99,235,0.12), transparent 55%),
    linear-gradient(165deg, #070b14 0%, #101a2e 48%, #0d1628 100%);
  background-attachment: fixed;
}
.stApp::before {
  content: "";
  position: fixed; inset: 0; pointer-events: none; z-index: 0;
  background-image:
    linear-gradient(rgba(232,213,163,0.03) 1px, transparent 1px),
    linear-gradient(90deg, rgba(232,213,163,0.03) 1px, transparent 1px);
  background-size: 48px 48px;
  mask-image: radial-gradient(ellipse 70% 60% at 50% 30%, black, transparent);
}

[data-testid="stAppViewContainer"] > .main {
  position: relative; z-index: 1;
  background: transparent !important;
}
[data-testid="stHeader"] {
  background: rgba(7,11,20,0.65) !important;
  backdrop-filter: blur(12px);
}
.block-container { padding-top: 1.4rem !important; max-width: 1180px; }
.stMarkdown, .stCaption, label, p, h1, h2, h3, h4 { color: #e8eef7; }
div[data-testid="stExpander"] {
  background: rgba(255,255,255,0.06);
  border: 1px solid rgba(232,213,163,0.16);
  border-radius: 14px;
}

section[data-testid="stSidebar"] {
  background:
    linear-gradient(180deg, rgba(11,18,32,0.98) 0%, rgba(16,26,46,0.98) 100%) !important;
  border-right: 1px solid rgba(232,213,163,0.12);
  backdrop-filter: blur(16px);
}
section[data-testid="stSidebar"] * { color: #d7deea !important; }
section[data-testid="stSidebar"] .stRadio label {
  font-weight: 500; letter-spacing: 0.01em;
  padding: 0.35rem 0.2rem;
  border-radius: 8px;
  transition: background 0.2s ease, color 0.2s ease;
}
section[data-testid="stSidebar"] .stRadio label:hover {
  background: rgba(196,163,90,0.08);
}
section[data-testid="stSidebar"] [data-baseweb="radio"] > div:first-child {
  background: transparent !important;
}

.nav-brand {
  font-family: "Instrument Serif", Georgia, serif !important;
  font-size: 1.55rem; font-weight: 400; letter-spacing: 0.03em;
  color: #f6f0e4 !important; margin-bottom: 0.15rem;
  animation: brandIn 0.7s ease both;
}
.nav-brand span {
  color: var(--gold) !important; font-style: italic;
}
.nav-hint {
  font-size: 0.78rem; color: #8b9bb4 !important; margin-bottom: 1rem;
  letter-spacing: 0.04em; text-transform: uppercase;
}
.meta-chip {
  display: inline-block; margin: 0.18rem 0.28rem 0.18rem 0;
  padding: 0.22rem 0.65rem; border-radius: 999px;
  background: rgba(196,163,90,0.12);
  border: 1px solid rgba(196,163,90,0.28);
  color: #e8d5a3 !important; font-size: 0.72rem; letter-spacing: 0.02em;
}

.hero-shell {
  position: relative; margin-bottom: 1.35rem; padding: 1.1rem 0 0.2rem;
  animation: riseIn 0.55s ease both;
}
.hero-kicker {
  display: inline-flex; align-items: center; gap: 0.45rem;
  font-size: 0.72rem; letter-spacing: 0.16em; text-transform: uppercase;
  color: #9a7b3c; margin-bottom: 0.45rem;
}
.hero-kicker::before {
  content: ""; width: 18px; height: 1px; background: var(--gold);
}
.hero-title {
  font-family: "Instrument Serif", Georgia, serif;
  font-size: clamp(1.9rem, 3vw, 2.45rem); font-weight: 400;
  color: #f4efe6; margin: 0 0 0.35rem 0; line-height: 1.15;
  text-shadow: 0 8px 30px rgba(0,0,0,0.25);
}
.hero-sub {
  color: #9aa8bd; margin: 0; max-width: 42rem; line-height: 1.55; font-size: 0.95rem;
}

.bubble-user, .bubble-assistant {
  padding: 1rem 1.15rem; border-radius: 16px; margin: 0.65rem 0;
  line-height: 1.6; animation: riseIn 0.35s ease both;
}
.bubble-user {
  background: linear-gradient(135deg, #1a4d45 0%, #0f766e 100%);
  color: #f0fdfa; margin-left: 16%;
  box-shadow: 0 10px 28px rgba(15,118,110,0.25);
}
.bubble-assistant {
  background: rgba(255,255,255,0.92); color: var(--text); margin-right: 10%;
  border: 1px solid rgba(255,255,255,0.65);
  box-shadow: 0 12px 32px rgba(0,0,0,0.12);
  backdrop-filter: blur(10px);
}
.source-pill {
  display: inline-block; margin: 0.25rem 0.4rem 0.25rem 0;
  padding: 0.28rem 0.75rem; border-radius: 999px;
  background: rgba(15,118,110,0.12); color: #0f766e;
  border: 1px solid rgba(15,118,110,0.28); font-size: 0.82rem;
}

.chunk-card, .fact-row, .metric-card, .stat-card, .quick-wrap {
  background: rgba(255,255,255,0.9);
  border: 1px solid rgba(255,255,255,0.55);
  border-radius: 16px; padding: 1rem 1.1rem; margin: 0.45rem 0;
  box-shadow: 0 14px 40px rgba(0,0,0,0.12);
  backdrop-filter: blur(12px);
  transition: transform 0.25s ease, box-shadow 0.25s ease;
}
.metric-card:hover, .stat-card:hover {
  transform: translateY(-3px);
  box-shadow: 0 18px 48px rgba(0,0,0,0.18);
}
.chunk-card h4 { margin: 0 0 0.35rem 0; font-size: 0.95rem; color: #132033; }
.chunk-card .meta, .metric-card .sub, .stat-card .l { color: #6b7c93; font-size: 0.78rem; }
.chunk-card .body { white-space: pre-wrap; font-size: 0.88rem; color: #334155; }
.metric-card .label {
  font-size: 0.78rem; letter-spacing: 0.06em; text-transform: uppercase; color: #6b7c93;
}
.metric-card .value {
  font-family: "Instrument Serif", Georgia, serif;
  font-size: 1.7rem; font-weight: 400; color: #0b1220; margin: 0.3rem 0;
}
.metric-card.corrected {
  border-color: rgba(196,163,90,0.55);
  background: linear-gradient(160deg, #fffdf7 0%, #f8efd8 100%);
}
.stat-card .n {
  font-family: "Instrument Serif", Georgia, serif;
  font-size: 1.85rem; font-weight: 400; color: #0f766e;
}
.quick-wrap { max-width: 760px; padding: 1.35rem; }

/* 豆包式桌面速查 */
.doubao-stage {
  min-height: 62vh; display: flex; flex-direction: column;
  align-items: center; justify-content: center;
  animation: riseIn 0.5s ease both; padding: 1rem 0 2rem;
}
.doubao-avatar {
  width: 64px; height: 64px; border-radius: 20px;
  background: linear-gradient(145deg, #c4a35a 0%, #0f766e 100%);
  display: flex; align-items: center; justify-content: center;
  font-family: "Instrument Serif", Georgia, serif;
  font-size: 1.6rem; color: #0b1220; margin-bottom: 1.1rem;
  box-shadow: 0 16px 40px rgba(196,163,90,0.28);
}
.doubao-hello {
  font-family: "Instrument Serif", Georgia, serif;
  font-size: clamp(1.8rem, 3.2vw, 2.4rem); color: #f4efe6;
  text-align: center; margin: 0 0 0.45rem; line-height: 1.2;
}
.doubao-desc {
  color: #8b9bb4; text-align: center; font-size: 0.95rem;
  margin: 0 0 1.5rem; max-width: 28rem;
}
.doubao-chips {
  display: flex; flex-wrap: wrap; gap: 0.65rem;
  justify-content: center; max-width: 720px; margin: 0 auto 1.2rem;
}
.doubao-chip {
  padding: 0.7rem 1rem; border-radius: 16px;
  background: rgba(255,255,255,0.08);
  border: 1px solid rgba(232,213,163,0.18);
  color: #e8eef7; font-size: 0.88rem; line-height: 1.35;
  backdrop-filter: blur(10px);
  transition: background 0.2s ease, border-color 0.2s ease, transform 0.2s ease;
}
.doubao-chip:hover {
  background: rgba(196,163,90,0.14);
  border-color: rgba(196,163,90,0.4);
  transform: translateY(-2px);
}
.doubao-thread {
  max-width: 820px; margin: 0 auto 1rem; width: 100%;
}
.doubao-composer {
  max-width: 820px; margin: 0 auto; width: 100%;
  padding: 0.85rem 1rem; border-radius: 22px;
  background: rgba(255,255,255,0.1);
  border: 1px solid rgba(232,213,163,0.22);
  box-shadow: 0 16px 48px rgba(0,0,0,0.22);
  backdrop-filter: blur(14px);
}

/* Login stage */
.login-stage {
  position: relative; min-height: 78vh;
  display: flex; flex-direction: column; align-items: center; justify-content: center;
  animation: riseIn 0.7s ease both;
}
.login-orb {
  position: absolute; width: 280px; height: 280px; border-radius: 50%;
  filter: blur(40px); opacity: 0.55; pointer-events: none;
  animation: drift 8s ease-in-out infinite alternate;
}
.login-orb.a {
  top: 8%; left: 18%;
  background: radial-gradient(circle, rgba(196,163,90,0.45), transparent 70%);
}
.login-orb.b {
  bottom: 12%; right: 16%;
  background: radial-gradient(circle, rgba(15,118,110,0.4), transparent 70%);
  animation-delay: -3s;
}
.login-brand-mark {
  font-family: "Instrument Serif", Georgia, serif;
  font-size: clamp(2.6rem, 5vw, 3.6rem); color: #f7f1e6;
  text-align: center; line-height: 1.05; margin: 0 0 0.55rem;
  letter-spacing: 0.01em;
}
.login-brand-mark em {
  font-style: italic; color: var(--gold-soft);
}
.login-tagline {
  text-align: center; color: #9aa8bd; font-size: 0.98rem;
  margin: 0 0 1.6rem; letter-spacing: 0.02em;
}
.login-panel {
  width: min(420px, 92vw);
  padding: 1.55rem 1.45rem 1.35rem;
  border-radius: 22px;
  background: linear-gradient(160deg, rgba(255,255,255,0.14), rgba(255,255,255,0.05));
  border: 1px solid rgba(232,213,163,0.22);
  box-shadow:
    0 30px 80px rgba(0,0,0,0.35),
    inset 0 1px 0 rgba(255,255,255,0.12);
  backdrop-filter: blur(18px);
}
.login-panel-title {
  color: #e8d5a3; font-size: 0.72rem; letter-spacing: 0.18em;
  text-transform: uppercase; margin-bottom: 0.85rem; text-align: center;
}
.login-foot {
  margin-top: 1.1rem; text-align: center; color: #6f7f96; font-size: 0.78rem;
}

div[data-testid="stForm"] {
  background: transparent !important;
  border: none !important;
}
.stButton > button[kind="primary"],
div[data-testid="stFormSubmitButton"] button {
  background: linear-gradient(135deg, #b8943f 0%, #d4b56a 48%, #a67c2a 100%) !important;
  color: #1a1205 !important; border: none !important;
  font-weight: 600 !important; letter-spacing: 0.04em;
  box-shadow: 0 10px 28px rgba(196,163,90,0.35) !important;
  transition: transform 0.2s ease, box-shadow 0.2s ease !important;
}
.stButton > button[kind="primary"]:hover,
div[data-testid="stFormSubmitButton"] button:hover {
  transform: translateY(-1px);
  box-shadow: 0 14px 34px rgba(196,163,90,0.45) !important;
}

[data-testid="stChatInput"] {
  background: rgba(255,255,255,0.9) !important;
  border: 1px solid rgba(232,213,163,0.35) !important;
  border-radius: 16px !important;
  box-shadow: 0 12px 36px rgba(0,0,0,0.16) !important;
}

@keyframes riseIn {
  from { opacity: 0; transform: translateY(14px); }
  to { opacity: 1; transform: translateY(0); }
}
@keyframes brandIn {
  from { opacity: 0; transform: translateY(6px); letter-spacing: 0.12em; }
  to { opacity: 1; transform: translateY(0); letter-spacing: 0.03em; }
}
@keyframes drift {
  from { transform: translate(0,0) scale(1); }
  to { transform: translate(18px,-12px) scale(1.08); }
}

@media (max-width: 768px) {
  .bubble-user, .bubble-assistant { margin-left: 0; margin-right: 0; }
  .hero-title { font-size: 1.7rem; }
}
</style>
""",
    unsafe_allow_html=True,
)

if _DESKTOP_MODE:
    st.markdown(
        """
<style>
[data-testid="stSidebar"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="stToolbar"],
header[data-testid="stHeader"],
#MainMenu, footer { display: none !important; visibility: hidden; }
.block-container {
  padding-top: 0.8rem !important;
  padding-bottom: 1rem !important;
  max-width: 460px !important;
}
section.main > div { padding-left: 0.4rem; padding-right: 0.4rem; }
.desktop-float-bar {
  display:flex; align-items:center; justify-content:space-between;
  gap:0.5rem; margin-bottom:0.55rem; color:#8b9bb4; font-size:0.78rem;
}
.desktop-float-bar strong { color:#e8d5a3; font-weight:600; letter-spacing:0.04em; }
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
        "user_role": "",
        "auth_token": "",
        "messages": [],
        "desktop_messages": [],
        "nav_page": NAV_BASE[0],
        "login_error": "",
        "launch_desktop_window": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def do_logout() -> None:
    st.session_state.authenticated = False
    st.session_state.user_name = ""
    st.session_state.user_label = ""
    st.session_state.user_role = ""
    st.session_state.auth_token = ""
    st.session_state.messages = []
    st.session_state.desktop_messages = []
    st.session_state.login_error = ""
    st.session_state.launch_desktop_window = False


def current_user_is_admin() -> bool:
    return st.session_state.get("user_role") == ROLE_ADMIN


def _apply_login(user) -> None:
    st.session_state.authenticated = True
    st.session_state.user_name = user.username
    st.session_state.user_label = user.label
    st.session_state.user_role = user.role
    st.session_state.auth_token = session_token(user.username)
    st.session_state.login_error = ""
    st.session_state.nav_page = NAV_BASE[0]


def try_desktop_token_login() -> bool:
    """独立桌面窗用 u/t 参数免二次登录。"""
    username = _query_get("u").strip()
    token = _query_get("t").strip()
    if not username or not token:
        return False
    expected = session_token(username)
    if not hmac.compare_digest(expected, token):
        return False
    for user in load_users():
        if hmac.compare_digest(user.username, username):
            _apply_login(user)
            return True
    return False


def desktop_query_string(username: str, token: str) -> str:
    return urlencode({"mode": "desktop", "u": username, "t": token})


def open_desktop_os_window(username: str, token: str) -> None:
    """在系统层打开可拖动的独立小窗（可放到桌面任意位置）。"""
    qs = desktop_query_string(username, token)
    payload = {
        "qs": qs,
        "title": "securities_desktop_qa",
        "features": (
            "width=440,height=780,left=64,top=64,"
            "menubar=no,toolbar=no,location=no,status=no,"
            "resizable=yes,scrollbars=yes"
        ),
    }
    components.html(
        f"""
<!DOCTYPE html>
<html><body style="margin:0;background:transparent;">
<script>
(function() {{
  const cfg = {json.dumps(payload, ensure_ascii=False)};
  const topWin = window.top || window.parent || window;
  let opened = null;
  try {{
    const base = new URL(topWin.location.href);
    base.search = '?' + cfg.qs;
    opened = topWin.open(base.toString(), cfg.title, cfg.features);
  }} catch (err) {{
    opened = null;
  }}
  const tip = document.createElement('div');
  tip.style.cssText = 'font:12px/1.4 Sora,Noto Sans SC,sans-serif;padding:2px 0;';
  if (opened) {{
    tip.style.color = '#8b9bb4';
    tip.textContent = '已打开系统级桌面窗，可拖到任意屏幕/桌面位置；可置顶或贴边。';
    try {{ opened.focus(); }} catch (e) {{}}
  }} else {{
    tip.style.color = '#c4a35a';
    tip.textContent = '弹窗被浏览器拦截：请允许本站弹出窗口后，再点一次「打开桌面悬浮窗」。';
  }}
  document.body.appendChild(tip);
}})();
</script>
</body></html>
""",
        height=28,
    )


def render_login_page() -> None:
    st.markdown(
        """
        <div class="login-stage">
          <div class="login-orb a"></div>
          <div class="login-orb b"></div>
          <div class="login-brand-mark">Securities <em>RAG</em></div>
          <p class="login-tagline">结构化财务检索 · 向量语义召回 · 时间感知路由</p>
          <div class="login-panel">
            <div class="login-panel-title">Secure Access</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 表单叠在面板视觉区下方，保持 Streamlit 交互
    left, mid, right = st.columns([1, 1.15, 1])
    with mid:
        with st.form("login_form", clear_on_submit=False):
            username = st.text_input("账号", placeholder="请输入账号")
            password = st.text_input("密码", type="password", placeholder="请输入密码")
            submitted = st.form_submit_button("进入系统", type="primary", use_container_width=True)

        if submitted:
            user = authenticate(username, password)
            if user:
                _apply_login(user)
                st.rerun()
            else:
                st.session_state.login_error = "账号或密码错误"

        if st.session_state.login_error:
            st.error(st.session_state.login_error)

        with st.expander("演示账号", expanded=False):
            for u in load_users():
                role_zh = "管理员（可进管理端）" if u.is_admin else "普通用户"
                st.caption(f"`{u.username}` / `{u.password}` · {u.label} · {role_zh}")

        st.markdown(
            '<div class="login-foot">Authorized lab access · 贵州茅台公告样例库</div>',
            unsafe_allow_html=True,
        )


def _hero(title: str, subtitle: str, kicker: str = "Workspace") -> None:
    st.markdown(
        f"""
        <div class="hero-shell">
          <div class="hero-kicker">{kicker}</div>
          <div class="hero-title">{title}</div>
          <p class="hero-sub">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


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
    _hero(
        "核心端 · 投研阅读器",
        "完整问答、引用来源与检索切片，面向深度投研阅读。",
        "Research Console",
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
    _hero(
        "盘后速查",
        "极简一问一答，适合收盘后快速核对数字。",
        "After Hours",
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


def _desktop_ask(question: str) -> None:
    """桌面速查：独立会话，豆包式一问一答气泡。"""
    q = question.strip()
    if not q:
        return
    st.session_state.desktop_messages.append({"role": "user", "content": q})
    with st.spinner("正在思考…"):
        try:
            result = ask_question(q)
            sources = extract_sources(result.answer)
            display = answer_without_source_lines(result.answer)
            st.session_state.desktop_messages.append(
                {
                    "role": "assistant",
                    "content": result.answer,
                    "display_answer": display,
                    "sources": sources,
                }
            )
        except ConfigError as exc:
            err = f"配置错误：{exc}"
            st.session_state.desktop_messages.append(
                {"role": "assistant", "content": err, "display_answer": err, "sources": []}
            )
        except Exception as exc:
            err = f"问答失败：{explain_db_connection_error(exc)}"
            st.session_state.desktop_messages.append(
                {"role": "assistant", "content": err, "display_answer": err, "sources": []}
            )


def render_desktop_widget(settings_error: Optional[str], *, standalone: bool = False) -> None:
    """豆包风格桌面速查：独立系统窗 / 页面内均可互动。"""
    if standalone:
        label = st.session_state.get("user_label") or st.session_state.get("user_name") or "访客"
        st.markdown(
            f"""
            <div class="desktop-float-bar">
              <strong>桌面速查</strong>
              <span>{label} · 可拖到桌面任意位置</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if settings_error:
        st.error(settings_error)
        return

    pending = st.session_state.pop("_desktop_pending", None)
    thread = st.session_state.desktop_messages
    key_prefix = "desk_os" if standalone else "desk_in"

    if not thread:
        st.markdown(
            """
            <div style="text-align:center;padding:0.4rem 0 0.8rem;">
              <div class="doubao-avatar" style="margin:0 auto 0.8rem;">S</div>
              <div class="doubao-hello" style="font-size:1.55rem;">有什么可以帮你的吗？</div>
              <p class="doubao-desc" style="margin:0.35rem auto 0.9rem;">点推荐问题或直接输入；本窗是系统级窗口，可拖到桌面。</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        chip_cols = st.columns(2)
        for i, prompt in enumerate(DESKTOP_PROMPTS):
            with chip_cols[i % 2]:
                if st.button(prompt, key=f"{key_prefix}_chip_{i}", use_container_width=True):
                    st.session_state._desktop_pending = prompt
                    st.rerun()
    else:
        for msg in thread:
            if msg["role"] == "user":
                render_bubble("user", msg["content"])
            else:
                render_bubble("assistant", msg.get("display_answer", msg["content"]))
                render_sources(msg.get("sources") or [])
        b1, b2 = st.columns([3, 1])
        with b2:
            if st.button("新对话", use_container_width=True, key=f"{key_prefix}_new_chat"):
                st.session_state.desktop_messages = []
                st.rerun()

    with st.form(f"{key_prefix}_doubao_form", clear_on_submit=True):
        q = st.text_input(
            "提问",
            placeholder="发消息或输入问题…",
            label_visibility="collapsed",
            key=f"{key_prefix}_doubao_q",
        )
        send = st.form_submit_button("发送", type="primary", use_container_width=True)

    if pending:
        _desktop_ask(pending)
        st.rerun()
    if send and q and q.strip():
        _desktop_ask(q)
        st.rerun()


def render_admin(settings_error: Optional[str]) -> None:
    _hero("管理端", "入库监控与更正链管理。", "Control Room")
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

# 独立桌面悬浮窗：系统级窗口，可拖到桌面
if _DESKTOP_MODE:
    if not st.session_state.authenticated:
        if not try_desktop_token_login():
            st.warning("桌面速查窗未授权，请从主站点击「打开桌面悬浮窗」，或在此登录。")
            render_login_page()
            st.stop()

    settings_error = _bootstrap_error
    try:
        get_engine_session()
    except ConfigError as exc:
        settings_error = str(exc)
    except Exception as exc:
        settings_error = f"加载配置失败: {exc}"

    render_desktop_widget(settings_error, standalone=True)
    st.stop()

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

is_admin = current_user_is_admin()
menu_items = nav_items_for_role(is_admin)
if st.session_state.nav_page not in menu_items:
    st.session_state.nav_page = NAV_BASE[0]

with st.sidebar:
    st.markdown(
        '<div class="nav-brand">Securities <span>RAG</span></div>',
        unsafe_allow_html=True,
    )
    role_hint = "管理员" if is_admin else "普通用户"
    st.markdown(
        f'<div class="nav-hint">Signed in · {st.session_state.user_label} · {role_hint}</div>',
        unsafe_allow_html=True,
    )
    page = st.radio(
        "功能菜单",
        menu_items,
        index=menu_items.index(st.session_state.nav_page),
        label_visibility="collapsed",
    )
    st.session_state.nav_page = page

    # 打开系统级桌面窗（可拖出浏览器、放到桌面）
    if st.button("🖥 打开桌面悬浮窗", use_container_width=True, key="open_desktop_os_window"):
        st.session_state.launch_desktop_window = True
    st.caption("独立系统窗口 · 可拖到桌面任意位置")

    if st.session_state.get("launch_desktop_window"):
        st.session_state.launch_desktop_window = False
        token = st.session_state.auth_token or session_token(st.session_state.user_name)
        open_desktop_os_window(st.session_state.user_name, token)

    st.markdown("---")
    st.markdown("### 系统状态")
    if settings is not None:
        st.markdown(
            f"""
            <span class="meta-chip">Embedding · {settings.embedding_model}</span>
            <span class="meta-chip">LLM · {settings.llm_model}</span>
            <span class="meta-chip">Top-K · {settings.rag_top_k}</span>
            <span class="meta-chip">角色 · {"admin" if is_admin else "user"}</span>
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
elif page == NAV_ADMIN:
    if not is_admin:
        st.error("当前账号无权访问管理端，请使用管理员账号登录（如 admin）。")
    else:
        render_admin(settings_error)
