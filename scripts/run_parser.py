"""
遍历 data/raw_pdfs/ 下的 PDF，完成解析、财务表入库与向量切片入库。

Usage (from project root):
    python scripts/run_parser.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

load_dotenv(PROJECT_ROOT / ".env")

from app.core.config import get_settings
from app.core.db import SessionLocal
from app.services.parser import PDFParseService


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    settings = get_settings()
    if not settings.dashscope_api_key:
        logging.error("未配置 DASHSCOPE_API_KEY，请检查项目根目录 .env")
        sys.exit(1)

    pdf_dir = settings.raw_pdfs_dir
    logging.info("PDF 目录: %s", pdf_dir)
    logging.info("Embedding 模型: %s (dim=%s)", settings.embedding_model, settings.embedding_dim)

    session = SessionLocal()
    try:
        service = PDFParseService(session=session, settings=settings)
        results = service.process_directory(pdf_dir)
    finally:
        session.close()

    if not results:
        logging.warning("没有处理任何文件。")
        return

    print("\n===== 解析汇总 =====")
    for r in results:
        flag = "SKIP" if r.skipped else "OK"
        print(
            f"[{flag}] id={r.document_id} | financial={r.financial_rows} | "
            f"chunks={r.chunks} | {r.title}"
        )
    print(
        f"合计: {len(results)} 个文件 | "
        f"入库 {sum(1 for r in results if not r.skipped)} | "
        f"跳过 {sum(1 for r in results if r.skipped)}"
    )


if __name__ == "__main__":
    main()
