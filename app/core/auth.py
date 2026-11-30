"""Streamlit 登录鉴权（账号来自环境变量 / Secrets）。"""

from __future__ import annotations

import hashlib
import hmac
import os
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class AppUser:
    username: str
    password: str
    display_name: str = ""

    @property
    def label(self) -> str:
        return self.display_name or self.username


def _parse_users(raw: str) -> list[AppUser]:
    """
    格式：user1:pass1:显示名1,user2:pass2:显示名2
    显示名可省略：user1:pass1,user2:pass2
    """
    users: list[AppUser] = []
    for part in (raw or "").split(","):
        part = part.strip()
        if not part:
            continue
        bits = part.split(":")
        if len(bits) < 2:
            continue
        username = bits[0].strip()
        password = bits[1].strip()
        display = bits[2].strip() if len(bits) >= 3 else username
        if username and password:
            users.append(AppUser(username=username, password=password, display_name=display))
    return users


def load_users() -> list[AppUser]:
    """优先级：APP_USERS → AUTH_USERNAME/AUTH_PASSWORD → 演示账号。"""
    from_env = _parse_users(os.getenv("APP_USERS", ""))
    if from_env:
        return from_env

    u = (os.getenv("AUTH_USERNAME") or "").strip()
    p = (os.getenv("AUTH_PASSWORD") or "").strip()
    if u and p:
        return [AppUser(username=u, password=p, display_name=u)]

    # 本地 / 演示默认账号（生产请用 Secrets 覆盖）
    return [
        AppUser(username="admin", password="admin123", display_name="管理员"),
        AppUser(username="analyst", password="analyst123", display_name="投研分析师"),
    ]


def authenticate(username: str, password: str) -> Optional[AppUser]:
    username = (username or "").strip()
    password = password or ""
    for user in load_users():
        if hmac.compare_digest(user.username, username) and hmac.compare_digest(
            user.password, password
        ):
            return user
    return None


def session_token(username: str) -> str:
    secret = os.getenv("AUTH_SESSION_SECRET", "securities-rag-demo-secret")
    raw = f"{username}:{secret}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()
