"""
将 document_chunks.embedding 列维度改为 vector(1024)。

Usage (from project root):
    python scripts/alter_db_dim.py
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


def main() -> None:
    settings = get_settings()
    print(f"Connecting: {settings.database_url}")

    engine = create_engine(settings.database_url, pool_pre_ping=True)

    with engine.begin() as conn:
        print("DROP COLUMN embedding ...")
        conn.execute(text("ALTER TABLE document_chunks DROP COLUMN IF EXISTS embedding"))

        print("ADD COLUMN embedding vector(1024) ...")
        conn.execute(
            text("ALTER TABLE document_chunks ADD COLUMN embedding vector(1024)")
        )

    print("Done. document_chunks.embedding is now vector(1024).")


if __name__ == "__main__":
    main()
