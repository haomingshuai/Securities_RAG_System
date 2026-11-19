"""
终端交互式 RAG 问答（含时间过滤 / 结构化财务 / 防幻觉验证）。

Usage (from project root):
    python scripts/test_chat.py

建议测试问题：
  1) 最新财务（应命中 2026Q3 三季报）: 茅台最新净利润是多少？
  2) 显式报告期: 茅台2026年第三季度净利润是多少？
  3) 防幻觉: 茅台在火星设立了几家分公司？

输入 exit / quit / q 退出。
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
from app.core.qa_engine import QAEngine


def print_contexts(engine_result) -> None:
    tf = engine_result.time_filter
    print("\n----- 时间过滤 -----")
    if tf:
        print(f"  kind={tf.kind} | {tf.describe()}")
        if tf.report_period:
            print(f"  report_period={tf.report_period}")
        if tf.document_ids:
            print(f"  document_ids={tf.document_ids}")
        if tf.metric_keywords:
            print(f"  metric_keywords={tf.metric_keywords}")
    else:
        print("  （无）")

    print("\n----- 结构化财务数据 -----")
    facts = engine_result.structured_facts or []
    if not facts:
        print("（无）")
    else:
        for i, fact in enumerate(facts, start=1):
            val = fact.metric_value_raw or fact.metric_value
            unit = fact.unit or ""
            print(
                f"[{i}] {fact.metric_name} = {val}{unit} | "
                f"period={fact.report_period} | doc={fact.document_title}"
            )

    print("\n----- 检索到的背景切片 -----")
    if not engine_result.contexts:
        print("（无）")
        return
    for i, ctx in enumerate(engine_result.contexts, start=1):
        page = f"第{ctx.page_number}页" if ctx.page_number else "页码未知"
        pub = ctx.publish_date.isoformat() if ctx.publish_date else "发布日未知/空"
        period = ctx.report_period or "-"
        preview = ctx.content.replace("\n", " ")
        if len(preview) > 120:
            preview = preview[:120] + "…"
        print(
            f"[{i}] {ctx.document_title}（{page}）"
            f"  publish={pub}  period={period}  distance={ctx.distance:.4f}\n"
            f"    {preview}"
        )


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    settings = get_settings()
    print("=" * 56)
    print("  证券公告 RAG 问答（输入 exit 退出）")
    print(f"  Embedding: {settings.embedding_model}")
    print(f"  LLM:       {settings.llm_model}")
    print(f"  Top-K:     {settings.rag_top_k}")
    print("  测试提示:")
    print("    · 茅台最新净利润是多少？  ← 应走 financial_data + 2026Q3 三季报")
    print("    · 茅台2026年第三季度净利润是多少？")
    print("    · 茅台在火星设立了几家分公司？")
    print("=" * 56)

    session = SessionLocal()
    try:
        engine = QAEngine(session=session, settings=settings)

        while True:
            try:
                question = input("\n你: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n再见。")
                break

            if not question:
                continue
            if question.lower() in {"exit", "quit", "q"}:
                print("再见。")
                break

            try:
                result = engine.ask(question)
            except Exception as exc:
                print(f"\n[错误] {exc}")
                continue

            print_contexts(result)
            print("\n----- AI 回答 -----")
            print(result.answer)
            print("-" * 56)
    finally:
        session.close()


if __name__ == "__main__":
    main()
