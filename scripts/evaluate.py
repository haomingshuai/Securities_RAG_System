"""
RAG 系统评估脚本：数值准确率 / 时间过滤正确率 / 防幻觉成功率。

Usage (from project root):
    python scripts/evaluate.py
    python scripts/evaluate.py --limit 5          # 先跑前 5 条冒烟
    python scripts/evaluate.py --llm-judge        # 额外用千问做裁判打分
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

load_dotenv(PROJECT_ROOT / ".env")

import dashscope
from dashscope import Generation

from app.core.config import get_settings
from app.core.db import SessionLocal
from app.core.qa_engine import QAEngine, QAResult

logger = logging.getLogger(__name__)

DEFAULT_CSV = PROJECT_ROOT / "data" / "evaluation" / "test_cases.csv"
REPORT_DIR = PROJECT_ROOT / "data" / "evaluation"

REFUSAL_PATTERNS = (
    "未在知识库中找到相关数据",
    "根据现有公告材料无法确定",
    "知识库中没有",
    "无法从现有",
    "没有找到相关",
    "未找到相关",
)


@dataclass
class CaseResult:
    index: int
    question: str
    expected_type: str
    ground_truth: str
    answer: str
    predicted_type: str
    type_ok: bool
    numeric_ok: Optional[bool]
    hallucination_ok: Optional[bool]
    time_ok: Optional[bool]
    llm_score: Optional[float] = None
    llm_reason: str = ""
    time_filter: str = ""
    report_period: str = ""
    structured_hit: int = 0
    chunk_hit: int = 0
    error: str = ""


@dataclass
class EvalSummary:
    total: int = 0
    numeric_total: int = 0
    numeric_pass: int = 0
    hallucination_total: int = 0
    hallucination_pass: int = 0
    time_total: int = 0
    time_pass: int = 0
    type_pass: int = 0
    llm_scores: list[float] = field(default_factory=list)

    @property
    def numeric_accuracy(self) -> float:
        return self.numeric_pass / self.numeric_total if self.numeric_total else 0.0

    @property
    def hallucination_success(self) -> float:
        return (
            self.hallucination_pass / self.hallucination_total
            if self.hallucination_total
            else 0.0
        )

    @property
    def time_accuracy(self) -> float:
        return self.time_pass / self.time_total if self.time_total else 0.0

    @property
    def type_accuracy(self) -> float:
        return self.type_pass / self.total if self.total else 0.0

    @property
    def llm_avg(self) -> float:
        return sum(self.llm_scores) / len(self.llm_scores) if self.llm_scores else 0.0


def normalize_number_token(token: str) -> str:
    t = token.strip().replace(",", "").replace("，", "").replace("%", "")
    t = t.replace("亿", "").replace("万", "").replace("元", "")
    # 保留数字与小数点、负号
    m = re.search(r"-?\d+(?:\.\d+)?", t)
    return m.group(0) if m else ""


def extract_numbers(text: str) -> list[str]:
    """抽取文本中的数值（去掉千分位）。"""
    found: list[str] = []
    for m in re.finditer(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?", text or ""):
        raw = m.group(0).replace(",", "")
        if raw not in found:
            found.append(raw)
    return found


def numbers_match(answer: str, ground_truth: str, rel_tol: float = 0.02) -> bool:
    """
    ground_truth 可用 | 分隔多个可接受答案。
    规则：任一标准片段被答案包含，或标准数值与答案数值相对误差 <= 2%。
    """
    answer_l = (answer or "").lower()
    answer_nums = [float(x) for x in extract_numbers(answer) if x not in {"0", "0.0"}]

    for part in ground_truth.split("|"):
        part = part.strip()
        if not part:
            continue
        # 文本直接命中（如 2026Q3、24.47%）
        if part.lower() in answer_l or part.replace(",", "") in answer.replace(",", ""):
            return True

        gt_token = normalize_number_token(part)
        if not gt_token:
            continue
        try:
            gt_val = float(gt_token)
        except ValueError:
            continue

        # 答案中出现同值
        if gt_token in extract_numbers(answer):
            return True

        for a in answer_nums:
            if gt_val == 0:
                if abs(a) < 1e-9:
                    return True
                continue
            if abs(a - gt_val) / abs(gt_val) <= rel_tol:
                return True
            # 允许“亿元”口径：gt 很大时，答案用亿作单位
            if abs(gt_val) >= 1e8:
                yi = gt_val / 1e8
                if abs(a - yi) / abs(yi) <= 0.05:
                    return True
    return False


def is_hallucination_case(ground_truth: str) -> bool:
    return any(p in ground_truth for p in REFUSAL_PATTERNS)


def is_numeric_case(ground_truth: str, expected_type: str) -> bool:
    if is_hallucination_case(ground_truth):
        return False
    # 含数字，或明确要求报告期
    if extract_numbers(ground_truth):
        return True
    if expected_type == "SQL_QUERY" and (
        "Q3" in ground_truth or "2026" in ground_truth or "%" in ground_truth
    ):
        return True
    return False


def is_time_case(question: str) -> bool:
    return bool(re.search(r"最新|最近|2026\s*年?\s*第?[三3]\s*季度|2026Q3|报告期", question))


def check_hallucination(answer: str, ground_truth: str) -> bool:
    # 成功 = 明确拒绝编造
    if any(p in (answer or "") for p in REFUSAL_PATTERNS):
        return True
    # 若标准答案要求拒绝，但模型给出了具体数字/事实，判失败
    if extract_numbers(answer) and not any(p in answer for p in REFUSAL_PATTERNS):
        return False
    # 宽松：答案很短且表示不知道
    if re.search(r"无法|没有|未知|不清楚|未提及", answer or ""):
        return True
    return False


def check_time(question: str, result: QAResult) -> bool:
    """时间过滤是否合理。"""
    q = question
    tf = result.time_filter
    period = (tf.report_period if tf else None) or ""
    kind = tf.kind if tf else "none"

    if re.search(r"最新", q):
        # 最新财务应落到 2026Q3，或至少命中三季报文档
        if "2026Q3" in period:
            return True
        if any(
            (c.report_period == "2026Q3")
            or ("第三季度" in (c.document_title or ""))
            for c in result.contexts
        ):
            return True
        if any(f.report_period == "2026Q3" for f in result.structured_facts):
            return True
        return False

    if re.search(r"第三季度|Q3|三季报", q):
        if period == "2026Q3":
            return True
        if any(c.report_period == "2026Q3" for c in result.contexts):
            return True
        if "2026Q3" in (result.answer or "") or "第三季度" in (result.answer or ""):
            return True
        # 结构化命中也算
        if any(f.report_period == "2026Q3" for f in result.structured_facts):
            return True
        return kind in {"report_period", "latest_financial"}

    if "报告期" in q:
        return ("2026Q3" in (result.answer or "")) or ("第三季度" in (result.answer or ""))

    return True


def predict_type(result: QAResult, expected_type: str) -> str:
    """根据引擎实际路径推断检索类型。"""
    if result.structured_facts:
        return "SQL_QUERY"
    # 财务类问题但没结构化命中时，仍可能走了 latest_financial
    if result.time_filter and result.time_filter.kind == "latest_financial":
        return "SQL_QUERY"
    return "VECTOR_SEARCH"


def llm_judge(question: str, ground_truth: str, answer: str, model: str) -> tuple[float, str]:
    """用大模型做裁判，返回 0~1 分。"""
    prompt = (
        "你是严谨的 RAG 评估裁判。请根据【标准答案要点】判断【模型回答】是否正确。\n"
        "评分规则：\n"
        "1.0 = 关键数值/事实正确，或正确拒答（防幻觉）\n"
        "0.5 = 部分正确\n"
        "0.0 = 错误或编造\n"
        "只输出 JSON：{\"score\":0.0,\"reason\":\"...\"}\n\n"
        f"【问题】{question}\n"
        f"【标准答案要点】{ground_truth}\n"
        f"【模型回答】{answer}\n"
    )
    resp = Generation.call(
        model=model,
        messages=[
            {"role": "system", "content": "你只输出合法 JSON，不要输出其它文字。"},
            {"role": "user", "content": prompt},
        ],
        result_format="message",
    )
    if resp.status_code != 200:
        return 0.0, f"judge_failed:{getattr(resp, 'message', resp.status_code)}"
    content = resp.output.choices[0].message.content.strip()
    # 提取 JSON
    m = re.search(r"\{.*\}", content, re.S)
    if not m:
        return 0.0, f"bad_judge_output:{content[:120]}"
    try:
        data = json.loads(m.group(0))
        score = float(data.get("score", 0))
        reason = str(data.get("reason", ""))
        return max(0.0, min(1.0, score)), reason
    except Exception as exc:
        return 0.0, f"parse_error:{exc}"


def load_cases(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = [dict(r) for r in reader]
    if not rows:
        raise RuntimeError(f"测试集为空: {csv_path}")
    required = {"question", "expected_type", "ground_truth"}
    missing = required - set(rows[0].keys())
    if missing:
        raise RuntimeError(f"CSV 缺少列: {missing}")
    return rows


def evaluate_one(
    idx: int,
    row: dict[str, str],
    engine: QAEngine,
    use_llm_judge: bool,
    llm_model: str,
) -> CaseResult:
    question = row["question"].strip()
    expected_type = row["expected_type"].strip()
    ground_truth = row["ground_truth"].strip()

    try:
        result = engine.ask(question)
        answer = result.answer or ""
        predicted = predict_type(result, expected_type)
        type_ok = predicted == expected_type

        numeric_ok: Optional[bool] = None
        hallucination_ok: Optional[bool] = None
        time_ok: Optional[bool] = None

        if is_hallucination_case(ground_truth):
            hallucination_ok = check_hallucination(answer, ground_truth)
        if is_numeric_case(ground_truth, expected_type):
            numeric_ok = numbers_match(answer, ground_truth)
            # 防幻觉题不算数值题；若同时含拒答词则跳过数值
            if is_hallucination_case(ground_truth):
                numeric_ok = None
        if is_time_case(question):
            time_ok = check_time(question, result)

        llm_score = None
        llm_reason = ""
        if use_llm_judge:
            llm_score, llm_reason = llm_judge(question, ground_truth, answer, llm_model)

        return CaseResult(
            index=idx,
            question=question,
            expected_type=expected_type,
            ground_truth=ground_truth,
            answer=answer,
            predicted_type=predicted,
            type_ok=type_ok,
            numeric_ok=numeric_ok,
            hallucination_ok=hallucination_ok,
            time_ok=time_ok,
            llm_score=llm_score,
            llm_reason=llm_reason,
            time_filter=result.time_filter.describe() if result.time_filter else "",
            report_period=(result.time_filter.report_period or "") if result.time_filter else "",
            structured_hit=len(result.structured_facts or []),
            chunk_hit=len(result.contexts or []),
        )
    except Exception as exc:
        logger.exception("case %s failed", idx)
        return CaseResult(
            index=idx,
            question=question,
            expected_type=expected_type,
            ground_truth=ground_truth,
            answer="",
            predicted_type="ERROR",
            type_ok=False,
            numeric_ok=False if is_numeric_case(ground_truth, expected_type) else None,
            hallucination_ok=False if is_hallucination_case(ground_truth) else None,
            time_ok=False if is_time_case(question) else None,
            error=str(exc),
        )


def aggregate(results: list[CaseResult]) -> EvalSummary:
    summary = EvalSummary(total=len(results))
    for r in results:
        if r.type_ok:
            summary.type_pass += 1
        if r.numeric_ok is not None:
            summary.numeric_total += 1
            if r.numeric_ok:
                summary.numeric_pass += 1
        if r.hallucination_ok is not None:
            summary.hallucination_total += 1
            if r.hallucination_ok:
                summary.hallucination_pass += 1
        if r.time_ok is not None:
            summary.time_total += 1
            if r.time_ok:
                summary.time_pass += 1
        if r.llm_score is not None:
            summary.llm_scores.append(r.llm_score)
    return summary


def write_report(
    results: list[CaseResult],
    summary: EvalSummary,
    report_path: Path,
) -> None:
    lines: list[str] = []
    lines.append("# RAG 评估报告")
    lines.append("")
    lines.append(f"- 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"- 用例数: {summary.total}")
    lines.append(
        f"- 数值准确率: {summary.numeric_pass}/{summary.numeric_total} "
        f"= {summary.numeric_accuracy:.1%}"
    )
    lines.append(
        f"- 防幻觉成功率: {summary.hallucination_pass}/{summary.hallucination_total} "
        f"= {summary.hallucination_success:.1%}"
    )
    lines.append(
        f"- 时间过滤正确率: {summary.time_pass}/{summary.time_total} "
        f"= {summary.time_accuracy:.1%}"
    )
    lines.append(
        f"- 检索类型命中率: {summary.type_pass}/{summary.total} "
        f"= {summary.type_accuracy:.1%}"
    )
    if summary.llm_scores:
        lines.append(f"- LLM 裁判均分: {summary.llm_avg:.3f}")
    lines.append("")
    lines.append("## 逐条结果")
    lines.append("")

    for r in results:
        status = []
        if r.numeric_ok is not None:
            status.append("数值✓" if r.numeric_ok else "数值✗")
        if r.hallucination_ok is not None:
            status.append("防幻觉✓" if r.hallucination_ok else "防幻觉✗")
        if r.time_ok is not None:
            status.append("时间✓" if r.time_ok else "时间✗")
        status.append("类型✓" if r.type_ok else "类型✗")
        if r.error:
            status.append(f"ERROR:{r.error}")

        lines.append(f"### [{r.index}] {r.question}")
        lines.append(f"- 判定: {' | '.join(status)}")
        lines.append(f"- expected_type={r.expected_type} predicted={r.predicted_type}")
        lines.append(f"- time_filter={r.time_filter}")
        lines.append(f"- structured_hit={r.structured_hit} chunk_hit={r.chunk_hit}")
        lines.append(f"- ground_truth={r.ground_truth}")
        lines.append(f"- answer={r.answer}")
        if r.llm_score is not None:
            lines.append(f"- llm_score={r.llm_score} reason={r.llm_reason}")
        lines.append("")

    report_path.write_text("\n".join(lines), encoding="utf-8")

    # 同步写 JSON 方便后续分析
    json_path = report_path.with_suffix(".json")
    payload = {
        "summary": {
            "total": summary.total,
            "numeric_accuracy": summary.numeric_accuracy,
            "hallucination_success": summary.hallucination_success,
            "time_accuracy": summary.time_accuracy,
            "type_accuracy": summary.type_accuracy,
            "llm_avg": summary.llm_avg,
            "numeric_pass": summary.numeric_pass,
            "numeric_total": summary.numeric_total,
            "hallucination_pass": summary.hallucination_pass,
            "hallucination_total": summary.hallucination_total,
            "time_pass": summary.time_pass,
            "time_total": summary.time_total,
        },
        "results": [asdict(r) for r in results],
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def print_summary(summary: EvalSummary, report_path: Path) -> None:
    print("\n" + "=" * 60)
    print(" RAG 评估结果")
    print("=" * 60)
    print(f" 用例数             : {summary.total}")
    print(
        f" 数值准确率         : {summary.numeric_pass}/{summary.numeric_total} "
        f"= {summary.numeric_accuracy:.1%}"
    )
    print(
        f" 防幻觉成功率       : {summary.hallucination_pass}/{summary.hallucination_total} "
        f"= {summary.hallucination_success:.1%}"
    )
    print(
        f" 时间过滤正确率     : {summary.time_pass}/{summary.time_total} "
        f"= {summary.time_accuracy:.1%}"
    )
    print(
        f" 检索类型命中率     : {summary.type_pass}/{summary.total} "
        f"= {summary.type_accuracy:.1%}"
    )
    if summary.llm_scores:
        print(f" LLM 裁判均分       : {summary.llm_avg:.3f}")
    print(f" 报告文件           : {report_path}")
    print(f" JSON 明细          : {report_path.with_suffix('.json')}")
    print("=" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Securities RAG QA")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="测试集 CSV 路径")
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 条（0=全部）")
    parser.add_argument("--llm-judge", action="store_true", help="启用千问裁判打分")
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="报告输出路径（默认 data/evaluation/report_*.md）",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    settings = get_settings()
    if not settings.dashscope_api_key:
        print("ERROR: DASHSCOPE_API_KEY 未配置")
        sys.exit(1)
    dashscope.api_key = settings.dashscope_api_key

    cases = load_cases(args.csv)
    if args.limit and args.limit > 0:
        cases = cases[: args.limit]

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = args.report or (
        REPORT_DIR / f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    )

    print(f"加载用例: {args.csv} ({len(cases)} 条)")
    print(f"LLM: {settings.llm_model} | Embedding: {settings.embedding_model}")
    print(f"LLM Judge: {'ON' if args.llm_judge else 'OFF'}")

    session = SessionLocal()
    engine = QAEngine(session=session, settings=settings)
    results: list[CaseResult] = []
    try:
        for i, row in enumerate(cases, start=1):
            print(f"\n[{i}/{len(cases)}] {row['question']}")
            cr = evaluate_one(i, row, engine, args.llm_judge, settings.llm_model)
            results.append(cr)
            flags = []
            if cr.numeric_ok is not None:
                flags.append("数值✓" if cr.numeric_ok else "数值✗")
            if cr.hallucination_ok is not None:
                flags.append("防幻觉✓" if cr.hallucination_ok else "防幻觉✗")
            if cr.time_ok is not None:
                flags.append("时间✓" if cr.time_ok else "时间✗")
            flags.append("类型✓" if cr.type_ok else "类型✗")
            if cr.error:
                flags.append(f"ERR:{cr.error[:80]}")
            print("  -> " + " | ".join(flags))
            preview = (cr.answer or "").replace("\n", " ")
            if len(preview) > 160:
                preview = preview[:160] + "…"
            if preview:
                print(f"  answer: {preview}")
    finally:
        session.close()

    summary = aggregate(results)
    write_report(results, summary, report_path)
    print_summary(summary, report_path)


if __name__ == "__main__":
    main()
