"""Streamlit 登录鉴权（账号来自环境变量 / Secrets）。"""

from __future__ import annotations

import hashlib
import hmac
import os
from dataclasses import dataclass
from typing import Optional


ROLE_ADMIN = "admin"
ROLE_USER = "user"


@dataclass(frozen=True)
class AppUser:
    username: str
    password: str
    display_name: str = ""
    role: str = ROLE_USER

    @property
    def label(self) -> str:
        return self.display_name or self.username

    @property
    def is_admin(self) -> bool:
        return self.role == ROLE_ADMIN


def _normalize_role(raw: str, username: str) -> str:
    role = (raw or "").strip().lower()
    if role in {ROLE_ADMIN, "管理员", "administrator"}:
        return ROLE_ADMIN
    if role in {ROLE_USER, "user", "analyst", "投研", "分析师"}:
        return ROLE_USER
    # 未写角色时：用户名为 admin 视为管理员
    if username.strip().lower() == "admin":
        return ROLE_ADMIN
    return ROLE_USER


def _parse_users(raw: str) -> list[AppUser]:
    """
    格式：
      user:pass:显示名:角色
      user:pass:显示名
      user:pass
    角色取值：admin / user（默认 user；用户名为 admin 时默认 admin）
    """
    users: list[AppUser] = []
    for part in (raw or "").split(","):
        part = part.strip()
        if not part:
            continue
        bits = [b.strip() for b in part.split(":")]
        if len(bits) < 2:
            continue
        username = bits[0]
        password = bits[1]
        display = bits[2] if len(bits) >= 3 and bits[2] else username
        role_raw = bits[3] if len(bits) >= 4 else ""
        # 兼容 3 段且第 3 段就是角色名
        if len(bits) == 3 and bits[2].lower() in {
            ROLE_ADMIN,
            ROLE_USER,
            "管理员",
            "analyst",
            "投研",
            "分析师",
        }:
            display = username
            role_raw = bits[2]
        if username and password:
            users.append(
                AppUser(
                    username=username,
                    password=password,
                    display_name=display,
                    role=_normalize_role(role_raw, username),
                )
            )
    return users


def load_users() -> list[AppUser]:
    """优先级：APP_USERS → AUTH_USERNAME/AUTH_PASSWORD → 演示账号。"""
    from_env = _parse_users(os.getenv("APP_USERS", ""))
    if from_env:
        return from_env

    u = (os.getenv("AUTH_USERNAME") or "").strip()
    p = (os.getenv("AUTH_PASSWORD") or "").strip()
    if u and p:
        return [
            AppUser(
                username=u,
                password=p,
                display_name=u,
                role=_normalize_role(os.getenv("AUTH_ROLE", ""), u),
            )
        ]

    return [
        AppUser(
            username="admin",
            password="admin123",
            display_name="管理员",
            role=ROLE_ADMIN,
        ),
        AppUser(
            username="analyst",
            password="analyst123",
            display_name="投研分析师",
            role=ROLE_USER,
        ),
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
