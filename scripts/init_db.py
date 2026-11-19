"""
Initialize PostgreSQL schema via SQLAlchemy.

Usage (from project root):
    python scripts/init_db.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Ensure project root is on sys.path so `app.*` imports work
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sqlalchemy import create_engine, text

from app.models.database import Base, Company, Document, DocumentChunk, FinancialData

# Default matches docker-compose.yml; override with DATABASE_URL env var
DEFAULT_DATABASE_URL = (
    "postgresql+psycopg2://securities:securities_pass@localhost:5432/securities_rag"
)


def main() -> None:
    database_url = os.getenv("DATABASE_URL", DEFAULT_DATABASE_URL)
    print(f"Connecting: {database_url}")

    engine = create_engine(database_url, pool_pre_ping=True, echo=False)

    # pgvector extension is required by DocumentChunk.embedding (Vector column)
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        print("pgvector extension ready.")

    # Create all tables defined on Base (Company / Document / FinancialData / DocumentChunk)
    Base.metadata.create_all(bind=engine)

    table_names = sorted(Base.metadata.tables.keys())
    print(f"Created / verified {len(table_names)} tables:")
    for name in table_names:
        print(f"  - {name}")

    # Touch model symbols so imports are not optimized away by linters
    _ = (Company, Document, FinancialData, DocumentChunk)
    print("Done.")


if __name__ == "__main__":
    main()
