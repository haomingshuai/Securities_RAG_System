"""
清空业务表数据（保留表结构）。

Usage (from project root):
    python scripts/clear_db.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
from sqlalchemy import create_engine, text

load_dotenv(PROJECT_ROOT / ".env")

from app.core.config import get_settings

TABLES = ("document_chunks", "financial_data", "documents", "companies")


def main() -> None:
    settings = get_settings()
    print(f"Connecting: {settings.database_url}")

    engine = create_engine(settings.database_url, pool_pre_ping=True)

    # CASCADE 处理外键；RESTART IDENTITY 重置自增 ID
    sql = (
        "TRUNCATE TABLE document_chunks, financial_data, documents, companies "
        "RESTART IDENTITY CASCADE"
    )

    with engine.begin() as conn:
        conn.execute(text(sql))

    print("Cleared tables:")
    for name in TABLES:
        print(f"  - {name}")
    print("Done.")


if __name__ == "__main__":
    main()
