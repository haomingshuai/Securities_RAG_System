"""
本地桌面悬浮窗：独立 OS 窗口，可拖到桌面任意位置（可置顶）。

用法（先启动 streamlit run app_web.py）：
    python scripts/desktop_widget.py
    python scripts/desktop_widget.py --url http://localhost:8501 --user admin
"""

from __future__ import annotations

import argparse
import os
import sys
import webbrowser
from pathlib import Path
from urllib.parse import urlencode

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

load_dotenv(PROJECT_ROOT / ".env")

from app.core.auth import session_token  # noqa: E402


def build_url(base: str, username: str) -> str:
    base = base.rstrip("/")
    qs = urlencode({"mode": "desktop", "u": username, "t": session_token(username)})
    return f"{base}/?{qs}"


def main() -> int:
    parser = argparse.ArgumentParser(description="打开 Securities RAG 桌面速查悬浮窗")
    parser.add_argument("--url", default=os.getenv("DESKTOP_WIDGET_URL", "http://localhost:8501"))
    parser.add_argument("--user", default=os.getenv("DESKTOP_WIDGET_USER", "admin"))
    parser.add_argument("--width", type=int, default=440)
    parser.add_argument("--height", type=int, default=780)
    parser.add_argument("--no-top", action="store_true", help="取消始终置顶")
    args = parser.parse_args()

    target = build_url(args.url, args.user)
    print(f"桌面速查窗口: {target}")

    try:
        import webview
    except ImportError:
        print("未安装 pywebview，改用系统浏览器打开（可拖到桌面）。")
        print("可选安装：pip install pywebview")
        webbrowser.open(target)
        return 0

    webview.create_window(
        "桌面速查 · Securities RAG",
        url=target,
        width=args.width,
        height=args.height,
        on_top=not args.no_top,
        resizable=True,
    )
    webview.start()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
