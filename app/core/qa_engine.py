"""
RAG 问答引擎：提问向量化 → 时间/财务结构化检索 → pgvector Top-K → 千问生成。
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Optional

import dashscope
from dashscope import Generation, TextEmbedding
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """你是一名专业的证券公告问答助手。
你必须严格依据用户消息中提供的「背景知识」回答问题，不得编造背景知识中不存在的数据或事实。
回答时请：
1. 用简洁、准确的中文给出结论；
2. 如涉及金额/比率，尽量保留原文单位与口径；
3. 结构化财务数据优先于文本切片；若结构化数据里已有与问题指标名称高度匹配的条目，必须直接采用，不得因存在其它相近指标而拒答；
4. 若同一指标同时存在「更正后数值」与「原数值」，必须采用更正后数值作为正式答案；
5. 若命中了更正数据（条目标注 is_correction=true，或提供了 previous_value_raw），必须在回答末尾单独一行加上：
   【特别提示】该数据已被最新的更正公告覆盖，原值为xxx
   （xxx 填原值；有单位则带单位）。这是强制要求，不得省略；
6. 若文本切片中已出现明确的时间、平台、表决票数等事实，必须据此作答，不得拒答；
7. 只有在背景知识（结构化+切片）中确实找不到答案时，才回答「未在知识库中找到相关数据」，绝对不允许自己编造；
8. 在答案末尾列出引用来源，格式为：【来源】公告名（第X页）；若仅有结构化数据，可写【来源】公告名（结构化财务数据）。"""

# 「最新 + 财务」触发结构化优先检索
FINANCIAL_QUERY_KEYWORDS = (
    "净利润",
    "利润",
    "营收",
    "营业收入",
    "营业总收入",
    "财务",
    "每股收益",
    "净资产",
    "总资产",
    "资产总计",
    "毛利率",
    "净利率",
    "现金流",
    "现金流量",
    "扣非",
    "收益率",
)

# 问题 → financial_data.metric_name 模糊匹配词（长触发词优先）
METRIC_ALIAS: list[tuple[str, tuple[str, ...]]] = [
    ("营业总收入", ("营业总收入", "营业收入")),
    ("归属于母公司股东的净利润", ("归属于母公司股东的净利润", "归属于上市公司股东的净利润", "净利润")),
    ("归属于上市公司股东的净利润", ("归属于上市公司股东的净利润", "归属于母公司股东的净利润", "净利润")),
    ("资产总计", ("资产总计", "总资产")),
    ("加权平均净资产收益率", ("加权平均净资产收益率", "净资产收益率")),
    ("基本每股收益", ("基本每股收益", "每股收益")),
    ("净利润", ("净利润",)),
    ("扣非", ("扣非", "非经常性")),
    ("营业收入", ("营业收入", "营业总收入", "营收")),
    ("营收", ("营业总收入", "营业收入", "营收")),
    ("每股收益", ("每股收益", "基本每股收益")),
    ("净资产收益率", ("加权平均净资产收益率", "净资产收益率")),
    ("净资产", ("净资产", "股东权益", "所有者权益")),
    ("总资产", ("资产总计", "总资产")),
    ("营业利润", ("营业利润",)),
    ("利润总额", ("利润总额",)),
    ("现金流", ("现金流", "现金流量")),
]

# 叙事/决议类问题的关键词召回（弥补纯向量 Top-K 漏检）
KEYWORD_HINTS: list[tuple[str, tuple[str, ...]]] = [
    ("表决", ("同意", "票", "议案")),
    ("议案", ("同意", "票", "议案")),
    ("章程", ("章程", "同意", "票")),
    ("董事会", ("董事会", "会议")),
    ("业绩说明会", ("业绩说明会", "路演", "15:00")),
]

_CN_QUARTER = {"一": "1", "二": "2", "三": "3", "四": "4", "1": "1", "2": "2", "3": "3", "4": "4"}
_REPORT_DOC_TYPES = ("quarterly_report", "annual_report", "interim_report")


@dataclass
class TimeFilter:
    """从用户问题解析出的时间约束。"""

    kind: str
    # none | latest_financial | latest_report | latest_180d | year | report_period
    label: str
    publish_after: Optional[date] = None
    publish_before: Optional[date] = None
    year: Optional[int] = None
    report_period: Optional[str] = None
    document_ids: list[int] = field(default_factory=list)
    metric_keywords: list[str] = field(default_factory=list)

    def describe(self) -> str:
        return self.label


@dataclass
class StructuredFact:
    """来自 financial_data 的结构化指标。"""

    report_period: str
    metric_name: str
    metric_value: Optional[float]
    metric_value_raw: Optional[str]
    unit: Optional[str]
    document_id: int
    document_title: str
    page_number: Optional[int] = None
    yoy_change: Optional[float] = None
    doc_status: Optional[str] = None
    is_correction: bool = False
    previous_value_raw: Optional[str] = None
    previous_unit: Optional[str] = None


@dataclass
class RetrievedChunk:
    chunk_id: int
    content: str
    document_title: str
    page_number: Optional[int]
    distance: float
    publish_date: Optional[date] = None
    report_period: Optional[str] = None
    extra_metadata: Optional[dict[str, Any]] = None


@dataclass
class QAResult:
    question: str
    answer: str
    contexts: list[RetrievedChunk]
    prompt: str
    model: str
    time_filter: Optional[TimeFilter] = None
    structured_facts: list[StructuredFact] = field(default_factory=list)


def period_sort_key(period: str) -> tuple[int, int, int]:
    """报告期排序键，越大越新。

    同年度内：Q4 > Q3 > H1/Q2 > Q1；裸年份（如 2026）排在同年度季报之后，
    避免资产负债表里的「2026」压过「2026Q3」。
    """
    p = (period or "").strip().upper()
    m = re.match(r"^(20\d{2})Q([1-4])$", p)
    if m:
        return (int(m.group(1)), int(m.group(2)), 2)
    m = re.match(r"^(20\d{2})H1$", p)
    if m:
        return (int(m.group(1)), 2, 2)
    m = re.match(r"^(20\d{2})$", p)
    if m:
        return (int(m.group(1)), 0, 1)
    return (0, 0, 0)


def extract_metric_keywords(question: str) -> list[str]:
    """从问题中推断要匹配的指标关键词。"""
    hits: list[str] = []
    for trigger, aliases in METRIC_ALIAS:
        if trigger in question:
            for a in aliases:
                if a not in hits:
                    hits.append(a)
    if not hits and any(k in question for k in FINANCIAL_QUERY_KEYWORDS):
        hits = ["净利润", "营业收入", "营业总收入", "资产总计"]
    return hits


def is_financial_question(question: str) -> bool:
    return any(k in question for k in FINANCIAL_QUERY_KEYWORDS)


def _clean_metric_name(name: str) -> str:
    """去掉财报项目序号前缀，便于精确匹配。"""
    n = (name or "").strip()
    n = re.sub(r"^[（(]?[一二三四五六七八九十0-9]+[、.．)）]\s*", "", n)
    n = re.sub(r"^[其中：:]+", "", n)
    return n.strip()


def rank_structured_facts(question: str, facts: list[StructuredFact]) -> list[StructuredFact]:
    """按与问题的匹配度重排，压制同比脏数据（如总资产=4.76）；更正数据优先。"""
    q = question or ""
    preferred = extract_metric_keywords(q)

    def score(fact: StructuredFact) -> tuple:
        name = fact.metric_name or ""
        clean = _clean_metric_name(name)
        exact = 0
        for i, kw in enumerate(preferred):
            if clean == kw or name == kw:
                exact = max(exact, 100 - i)
            elif kw in clean or kw in name:
                exact = max(exact, 70 - i)
        # 问「资产总计」时强力压制「总资产」同比脏值
        if "资产总计" in q and "资产总计" in clean:
            exact += 50
        if "资产总计" in q and clean == "总资产":
            exact -= 40
        if "营业总收入" in q and "营业总收入" in clean:
            exact += 50
        if "营业收入" in q and "营业总收入" not in q and clean in {"营业收入", "其中：营业收入"}:
            exact += 30

        val = abs(fact.metric_value) if fact.metric_value is not None else 0.0
        # 余额类绝对额通常很大；过小更像同比%
        magnitude = 0
        if any(k in clean for k in ("资产总计", "营业总收入", "营业收入", "净利润", "利润总额", "营业利润")):
            if val >= 1e8:
                magnitude = 30
            elif val < 100:
                magnitude = -50
        # 每股收益 / 收益率允许小数
        if "每股收益" in clean or "收益率" in clean:
            magnitude = 10

        # 更正公告数据绝对优先；已失效(superseded)垫底
        status_boost = 0
        if fact.is_correction or fact.doc_status == "corrected":
            status_boost = 200
        elif fact.doc_status == "superseded":
            status_boost = -200

        return (status_boost, exact, magnitude, -len(clean))

    return sorted(facts, key=score, reverse=True)


def parse_time_filter(question: str, today: Optional[date] = None) -> TimeFilter:
    """从问题中提取时间词，生成检索过滤条件。"""
    today = today or date.today()
    q = (question or "").strip()

    # 1) 显式报告期（含 2026年Q3 / 2026Q3 / 三季报 / 前三季度）
    m = re.search(
        r"(20\d{2})\s*年\s*第?\s*([一二三四1-4])\s*季度"
        r"|(20\d{2})\s*年?\s*[Qq]\s*([1-4])"
        r"|(20\d{2})\s*年?\s*([一二三四1-4])\s*季报",
        q,
    )
    if m:
        if m.group(1):
            year, qn = m.group(1), _CN_QUARTER[m.group(2)]
        elif m.group(3):
            year, qn = m.group(3), m.group(4)
        else:
            year, qn = m.group(5), _CN_QUARTER[m.group(6)]
        period = f"{year}Q{qn}"
        return TimeFilter(
            kind="report_period",
            label=f"报告期={period}",
            report_period=period,
            year=int(year),
            metric_keywords=extract_metric_keywords(q),
        )

    # 「2026年前三季度」→ 优先按年份检索（库内累计数常落在 period=2026）
    m = re.search(r"(20\d{2})\s*年\s*前三季度|(20\d{2})\s*年前三季", q)
    if m:
        year = int(m.group(1) or m.group(2))
        return TimeFilter(
            kind="year",
            label=f"前三季度/累计≈年份={year}",
            year=year,
            publish_after=date(year, 1, 1),
            publish_before=date(year + 1, 1, 1),
            metric_keywords=extract_metric_keywords(q),
        )

    m = re.search(r"(20\d{2})\s*年\s*半年度|(20\d{2})\s*[Hh]\s*1", q)
    if m:
        year = m.group(1) or m.group(2)
        period = f"{year}H1"
        return TimeFilter(
            kind="report_period",
            label=f"报告期={period}",
            report_period=period,
            year=int(year),
            metric_keywords=extract_metric_keywords(q),
        )

    m = re.search(r"(20\d{2})\s*年(?:年度)?(?:报告|年报)?(?!\s*第)", q)
    if m and not re.search(r"(20\d{2})\s*年\s*第|(20\d{2})\s*年?\s*[Qq]\s*[1-4]|(20\d{2})\s*年?\s*[一二三四1-4]\s*季报", q):
        year = int(m.group(1))
        return TimeFilter(
            kind="year",
            label=f"年份={year}",
            year=year,
            publish_after=date(year, 1, 1),
            publish_before=date(year + 1, 1, 1),
            metric_keywords=extract_metric_keywords(q),
        )

    # 2) 最新 / 最近
    if re.search(r"最新|最近", q):
        metric_keywords = extract_metric_keywords(q)
        if is_financial_question(q):
            return TimeFilter(
                kind="latest_financial",
                label="最新财务：优先 financial_data 最新报告期 + 对应财报切片",
                metric_keywords=metric_keywords,
            )
        # 非财务「最新」：放宽到 180 天，并优先最新一份季报/年报
        after = today - timedelta(days=180)
        return TimeFilter(
            kind="latest_report",
            label=f"最新公告：优先最新季报/年报，否则近180天（>={after.isoformat()}）",
            publish_after=after,
        )

    # 3) 去年 / 今年
    if "去年" in q:
        year = today.year - 1
        return TimeFilter(
            kind="year",
            label=f"去年={year}",
            year=year,
            publish_after=date(year, 1, 1),
            publish_before=date(year + 1, 1, 1),
            metric_keywords=extract_metric_keywords(q),
        )

    if "今年" in q:
        year = today.year
        return TimeFilter(
            kind="year",
            label=f"今年={year}",
            year=year,
            publish_after=date(year, 1, 1),
            publish_before=date(year + 1, 1, 1),
            metric_keywords=extract_metric_keywords(q),
        )

    return TimeFilter(
        kind="none",
        label="无时间过滤",
        metric_keywords=extract_metric_keywords(q),
    )


class QAEngine:
    def __init__(self, session: Session, settings: Optional[Settings] = None):
        self.session = session
        self.settings = settings or get_settings()
        if not self.settings.dashscope_api_key:
            raise RuntimeError("DASHSCOPE_API_KEY 未配置，请检查 .env")
        dashscope.api_key = self.settings.dashscope_api_key

    # ------------------------------------------------------------------
    # Embedding
    # ------------------------------------------------------------------
    def embed_query(self, question: str) -> list[float]:
        question = (question or "").strip()
        if not question:
            raise ValueError("问题不能为空")

        resp = TextEmbedding.call(
            model=self.settings.embedding_model,
            input=question,
        )
        if resp.status_code != 200:
            raise RuntimeError(
                f"提问向量化失败: status={resp.status_code}, "
                f"code={getattr(resp, 'code', None)}, message={getattr(resp, 'message', None)}"
            )

        embeddings = resp.output.get("embeddings") or []
        if not embeddings:
            raise RuntimeError("Embedding 返回为空")

        vector = embeddings[0]["embedding"]
        expected = self.settings.embedding_dim
        if len(vector) != expected:
            raise RuntimeError(f"向量维度不匹配: expect={expected}, got={len(vector)}")
        return vector

    # ------------------------------------------------------------------
    # Structured financial_data lookup
    # ------------------------------------------------------------------
    def resolve_latest_report_period(self) -> Optional[str]:
        """从 financial_data / 财报文档中解析最新报告期（忽略已失效公告）。"""
        periods = self.session.execute(
            text(
                """
                SELECT DISTINCT f.report_period
                FROM financial_data f
                JOIN documents d ON d.id = f.document_id
                WHERE f.report_period IS NOT NULL
                  AND d.status <> 'superseded'
                """
            )
        ).scalars().all()
        if not periods:
            periods = self.session.execute(
                text(
                    """
                    SELECT DISTINCT report_period FROM documents
                    WHERE report_period IS NOT NULL
                      AND status <> 'superseded'
                      AND (doc_type = ANY(:types) OR status = 'corrected')
                    """
                ),
                {"types": list(_REPORT_DOC_TYPES)},
            ).scalars().all()
        if not periods:
            return None
        return max(periods, key=period_sort_key)

    def _row_to_structured_fact(self, row: Any) -> StructuredFact:
        page = row.get("page_number")
        page_num = int(page) if page and str(page).isdigit() else None
        meta = row.get("extra_metadata") or {}
        if isinstance(meta, str):
            meta = {}
        prev_raw = meta.get("previous_value_raw") if isinstance(meta, dict) else None
        prev_unit = meta.get("previous_unit") if isinstance(meta, dict) else None
        is_corr = bool(
            (isinstance(meta, dict) and meta.get("is_correction"))
            or row.get("doc_status") == "corrected"
            or ("更正" in (row.get("document_title") or ""))
        )
        return StructuredFact(
            report_period=row["report_period"],
            metric_name=row["metric_name"],
            metric_value=float(row["metric_value"])
            if row["metric_value"] is not None
            else None,
            metric_value_raw=row["metric_value_raw"],
            unit=row["unit"],
            document_id=row["document_id"],
            document_title=row["document_title"],
            page_number=page_num,
            yoy_change=float(row["yoy_change"])
            if row["yoy_change"] is not None
            else None,
            doc_status=row.get("doc_status"),
            is_correction=is_corr,
            previous_value_raw=str(prev_raw) if prev_raw is not None else None,
            previous_unit=str(prev_unit) if prev_unit is not None else None,
        )

    def _attach_superseded_previous_values(
        self,
        facts: list[StructuredFact],
        period: Optional[str],
    ) -> list[StructuredFact]:
        """若更正条目缺少原值，从 superseded 原公告同名指标补齐。"""
        need = [
            f
            for f in facts
            if f.is_correction and not f.previous_value_raw and f.metric_name
        ]
        if not need:
            return facts

        params: dict[str, Any] = {}
        name_likes = []
        for i, f in enumerate(need):
            key = f"n{i}"
            name_likes.append(f"f.metric_name ILIKE :{key}")
            params[key] = f"%{_clean_metric_name(f.metric_name)}%"
        where = [
            "d.status = 'superseded'",
            "(" + " OR ".join(name_likes) + ")",
        ]
        if period:
            where.append("f.report_period = :period")
            params["period"] = period

        sql = text(
            f"""
            SELECT f.metric_name, f.metric_value_raw, f.unit, f.report_period
            FROM financial_data f
            JOIN documents d ON d.id = f.document_id
            WHERE {' AND '.join(where)}
            ORDER BY f.id ASC
            """
        )
        old_rows = self.session.execute(sql, params).mappings().all()
        if not old_rows:
            return facts

        for fact in need:
            clean = _clean_metric_name(fact.metric_name)
            for old in old_rows:
                old_clean = _clean_metric_name(old["metric_name"] or "")
                if clean in old_clean or old_clean in clean or clean == old_clean:
                    fact.previous_value_raw = old["metric_value_raw"]
                    fact.previous_unit = old["unit"] or fact.unit
                    break
        return facts

    def query_structured_financials(
        self,
        time_filter: TimeFilter,
    ) -> list[StructuredFact]:
        """按报告期 + 指标关键词查询 financial_data；更正数据优先，排除已失效原文主导结果。"""
        period = time_filter.report_period
        if time_filter.kind == "latest_financial" and not period:
            period = self.resolve_latest_report_period()
            if period:
                time_filter.report_period = period
                time_filter.label = (
                    f"最新财务：report_period={period}（来自 financial_data）"
                )

        if not period and time_filter.kind not in {"report_period", "latest_financial", "year"}:
            return []

        params: dict[str, Any] = {}
        where = [
            # 主结果排除已被更正替代的旧公告
            "d.status <> 'superseded'",
        ]

        if period:
            where.append("f.report_period = :period")
            params["period"] = period
        elif time_filter.kind == "year" and time_filter.year is not None:
            where.append("f.report_period LIKE :year_prefix")
            params["year_prefix"] = f"{time_filter.year}%"

        keywords = time_filter.metric_keywords or []
        if keywords:
            likes = []
            for i, kw in enumerate(keywords):
                key = f"kw{i}"
                likes.append(f"f.metric_name ILIKE :{key}")
                params[key] = f"%{kw}%"
            where.append("(" + " OR ".join(likes) + ")")

        sql = text(
            f"""
            SELECT
                f.report_period,
                f.metric_name,
                f.metric_value,
                f.metric_value_raw,
                f.unit,
                f.yoy_change,
                f.document_id,
                f.extra_metadata AS extra_metadata,
                d.title AS document_title,
                d.status::text AS doc_status,
                (f.extra_metadata ->> 'page_number') AS page_number
            FROM financial_data f
            JOIN documents d ON d.id = f.document_id
            WHERE {' AND '.join(where)}
            ORDER BY
              CASE d.status::text
                WHEN 'corrected' THEN 0
                WHEN 'original' THEN 1
                ELSE 2
              END,
              length(f.metric_name) ASC,
              f.id ASC
            LIMIT 30
            """
        )
        rows = self.session.execute(sql, params).mappings().all()

        facts: list[StructuredFact] = []
        doc_ids: list[int] = []
        for row in rows:
            if len(row["metric_name"] or "") > 40:
                continue
            fact = self._row_to_structured_fact(row)
            facts.append(fact)
            if row["document_id"] not in doc_ids:
                doc_ids.append(row["document_id"])

        if not facts:
            for row in rows[:8]:
                fact = self._row_to_structured_fact(row)
                facts.append(fact)
                if row["document_id"] not in doc_ids:
                    doc_ids.append(row["document_id"])

        facts = self._attach_superseded_previous_values(facts, period)

        # 同指标去重：更正版优先保留
        deduped: list[StructuredFact] = []
        seen_metrics: set[str] = set()
        for fact in rank_structured_facts(
            " ".join(time_filter.metric_keywords + [time_filter.label or ""]),
            facts,
        ):
            key = _clean_metric_name(fact.metric_name)
            if key in seen_metrics and not fact.is_correction:
                continue
            if key in seen_metrics and fact.is_correction:
                # 替换已有非更正条目
                deduped = [x for x in deduped if _clean_metric_name(x.metric_name) != key]
            seen_metrics.add(key)
            deduped.append(fact)

        facts = deduped

        if doc_ids:
            # 更正文档排前面，便于向量检索锁定
            corr_ids = [f.document_id for f in facts if f.is_correction]
            time_filter.document_ids = list(dict.fromkeys(corr_ids + doc_ids))
        elif period:
            doc_rows = self.session.execute(
                text(
                    """
                    SELECT id FROM documents
                    WHERE report_period = :period
                      AND status <> 'superseded'
                      AND (
                        doc_type = ANY(:types)
                        OR status = 'corrected'
                        OR title ILIKE '%更正%'
                      )
                    ORDER BY
                      CASE status::text WHEN 'corrected' THEN 0 ELSE 1 END,
                      id
                    """
                ),
                {"period": period, "types": list(_REPORT_DOC_TYPES)},
            ).scalars().all()
            time_filter.document_ids = list(doc_rows)

        return facts[:8]

    def resolve_latest_report_document_ids(self) -> tuple[Optional[str], list[int]]:
        """找到最新一份季报/年报文档。"""
        rows = self.session.execute(
            text(
                """
                SELECT id, report_period, publish_date, title
                FROM documents
                WHERE doc_type = ANY(:types)
                """
            ),
            {"types": list(_REPORT_DOC_TYPES)},
        ).mappings().all()
        if not rows:
            return None, []

        def row_key(r: Any) -> tuple:
            return (
                period_sort_key(r["report_period"] or ""),
                r["publish_date"] or date.min,
                r["id"],
            )

        best = max(rows, key=row_key)
        return best["report_period"], [best["id"]]

    # ------------------------------------------------------------------
    # Vector retrieval
    # ------------------------------------------------------------------
    def retrieve(
        self,
        query_vector: list[float],
        top_k: Optional[int] = None,
        time_filter: Optional[TimeFilter] = None,
    ) -> list[RetrievedChunk]:
        top_k = top_k or self.settings.rag_top_k
        time_filter = time_filter or TimeFilter(kind="none", label="无时间过滤")

        where_extra: list[str] = [
            # 默认不检索已被更正替代的旧公告切片（更正公告本身 status=corrected 会保留）
            "d.status <> 'superseded'",
        ]
        params: dict[str, Any] = {"top_k": top_k}

        if time_filter.kind == "latest_financial":
            # 优先锁定结构化命中的文档；否则按最新报告期
            if time_filter.document_ids:
                where_extra.append("d.id = ANY(:doc_ids)")
                params["doc_ids"] = list(time_filter.document_ids)
            elif time_filter.report_period:
                where_extra.append(
                    "(d.report_period = :report_period OR d.id IN ("
                    " SELECT id FROM documents "
                    " WHERE doc_type = ANY(:report_types) AND report_period = :report_period"
                    "))"
                )
                params["report_period"] = time_filter.report_period
                params["report_types"] = list(_REPORT_DOC_TYPES)
            else:
                period, doc_ids = self.resolve_latest_report_document_ids()
                if doc_ids:
                    where_extra.append("d.id = ANY(:doc_ids)")
                    params["doc_ids"] = doc_ids
                    time_filter.report_period = period
                    time_filter.document_ids = doc_ids
                    time_filter.label = f"最新财报文档: id={doc_ids}, period={period}"

        elif time_filter.kind == "latest_report":
            period, doc_ids = self.resolve_latest_report_document_ids()
            if doc_ids:
                # 最新财报 OR 近 180 天（含 publish_date 为空但报告期最新的文档）
                where_extra.append(
                    "("
                    " d.id = ANY(:doc_ids) OR "
                    " (d.publish_date IS NOT NULL AND d.publish_date >= :publish_after) OR "
                    " (d.publish_date IS NULL AND d.report_period = :latest_period)"
                    ")"
                )
                params["doc_ids"] = doc_ids
                params["publish_after"] = time_filter.publish_after
                params["latest_period"] = period
                time_filter.report_period = period
                time_filter.document_ids = doc_ids
            elif time_filter.publish_after:
                where_extra.append(
                    "("
                    " (d.publish_date IS NOT NULL AND d.publish_date >= :publish_after) OR "
                    " d.doc_type = ANY(:report_types)"
                    ")"
                )
                params["publish_after"] = time_filter.publish_after
                params["report_types"] = list(_REPORT_DOC_TYPES)

        elif time_filter.kind == "latest_180d" and time_filter.publish_after:
            where_extra.append(
                "("
                " (d.publish_date IS NOT NULL AND d.publish_date >= :publish_after) OR "
                " d.doc_type = ANY(:report_types)"
                ")"
            )
            params["publish_after"] = time_filter.publish_after
            params["report_types"] = list(_REPORT_DOC_TYPES)

        elif time_filter.kind == "report_period" and time_filter.report_period:
            where_extra.append(
                "(d.report_period = :report_period OR d.title ILIKE :period_like)"
            )
            params["report_period"] = time_filter.report_period
            y = time_filter.report_period[:4]
            qn = time_filter.report_period[-1]
            cn = {"1": "一", "2": "二", "3": "三", "4": "四"}.get(qn, qn)
            params["period_like"] = f"%{y}%第%{cn}%季度%"

        elif time_filter.kind == "year" and time_filter.year is not None:
            where_extra.append(
                "("
                "d.report_period LIKE :year_prefix OR "
                "(d.publish_date IS NOT NULL AND d.publish_date >= :publish_after "
                "AND d.publish_date < :publish_before) OR "
                "d.title LIKE :year_like"
                ")"
            )
            params["year_prefix"] = f"{time_filter.year}%"
            params["year_like"] = f"%{time_filter.year}%"
            params["publish_after"] = time_filter.publish_after or date(time_filter.year, 1, 1)
            params["publish_before"] = time_filter.publish_before or date(
                time_filter.year + 1, 1, 1
            )

        where_sql = (" AND " + " AND ".join(where_extra)) if where_extra else ""

        sql = text(
            f"""
            SELECT
                c.id AS chunk_id,
                c.content AS content,
                c.page_number AS page_number,
                c.extra_metadata AS extra_metadata,
                d.title AS document_title,
                d.publish_date AS publish_date,
                d.report_period AS report_period,
                (c.embedding <=> CAST(:query_vec AS vector)) AS distance
            FROM document_chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE c.embedding IS NOT NULL
            {where_sql}
            ORDER BY c.embedding <=> CAST(:query_vec AS vector)
            LIMIT :top_k
            """
        )

        params["query_vec"] = "[" + ",".join(str(float(x)) for x in query_vector) + "]"
        rows = self.session.execute(sql, params).mappings().all()

        results: list[RetrievedChunk] = []
        for row in rows:
            meta = row["extra_metadata"] or {}
            title = row["document_title"] or meta.get("document_title") or "未知公告"
            page = row["page_number"] if row["page_number"] is not None else meta.get("page_number")
            results.append(
                RetrievedChunk(
                    chunk_id=row["chunk_id"],
                    content=row["content"],
                    document_title=title,
                    page_number=page,
                    distance=float(row["distance"]),
                    publish_date=row["publish_date"],
                    report_period=row["report_period"],
                    extra_metadata=meta if isinstance(meta, dict) else None,
                )
            )
        return results

    def retrieve_by_keywords(
        self,
        question: str,
        limit: int = 3,
        time_filter: Optional[TimeFilter] = None,
    ) -> list[RetrievedChunk]:
        """关键词补召回：解决表决结果等短句被向量检索漏掉的问题。"""
        terms: list[str] = []
        for trigger, hints in KEYWORD_HINTS:
            if trigger in question:
                for h in hints:
                    if h not in terms:
                        terms.append(h)
        # 问题里直接出现的强信号词
        for token in ("同意", "反对", "弃权", "表决", "议案", "章程", "路演"):
            if token in question and token not in terms:
                terms.append(token)
        if not terms:
            return []

        likes = []
        params: dict[str, Any] = {"limit": limit}
        for i, term in enumerate(terms[:4]):
            key = f"t{i}"
            likes.append(f"c.content ILIKE :{key}")
            params[key] = f"%{term}%"

        where_time = ""
        if time_filter and time_filter.kind == "year" and time_filter.year is not None:
            where_time = " AND (d.report_period LIKE :year_prefix OR d.title LIKE :year_like)"
            params["year_prefix"] = f"{time_filter.year}%"
            params["year_like"] = f"%{time_filter.year}%"

        sql = text(
            f"""
            SELECT
                c.id AS chunk_id,
                c.content AS content,
                c.page_number AS page_number,
                c.extra_metadata AS extra_metadata,
                d.title AS document_title,
                d.publish_date AS publish_date,
                d.report_period AS report_period,
                0.0::float AS distance
            FROM document_chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE ({' OR '.join(likes)})
            {where_time}
            ORDER BY c.id
            LIMIT :limit
            """
        )
        rows = self.session.execute(sql, params).mappings().all()
        results: list[RetrievedChunk] = []
        for row in rows:
            meta = row["extra_metadata"] or {}
            results.append(
                RetrievedChunk(
                    chunk_id=row["chunk_id"],
                    content=row["content"],
                    document_title=row["document_title"] or "未知公告",
                    page_number=row["page_number"],
                    distance=0.0,
                    publish_date=row["publish_date"],
                    report_period=row["report_period"],
                    extra_metadata=meta if isinstance(meta, dict) else None,
                )
            )
        return results

    @staticmethod
    def merge_chunks(
        primary: list[RetrievedChunk],
        extra: list[RetrievedChunk],
        limit: int,
    ) -> list[RetrievedChunk]:
        seen = {c.chunk_id for c in primary}
        merged = list(primary)
        for c in extra:
            if c.chunk_id in seen:
                continue
            merged.append(c)
            seen.add(c.chunk_id)
            if len(merged) >= limit:
                break
        return merged[:limit]

    # ------------------------------------------------------------------
    # Prompt + Generation
    # ------------------------------------------------------------------
    def build_prompt(
        self,
        question: str,
        contexts: list[RetrievedChunk],
        time_filter: Optional[TimeFilter] = None,
        structured_facts: Optional[list[StructuredFact]] = None,
    ) -> str:
        structured_facts = structured_facts or []

        if structured_facts:
            s_parts = []
            for i, fact in enumerate(structured_facts, start=1):
                val = fact.metric_value_raw or (
                    f"{fact.metric_value}" if fact.metric_value is not None else "N/A"
                )
                unit = fact.unit or ""
                yoy = ""
                if fact.yoy_change is not None:
                    yoy = f"｜同比={fact.yoy_change:.2%}"
                page = f"第{fact.page_number}页" if fact.page_number else "结构化财务数据"
                corr_flag = ""
                if fact.is_correction or fact.doc_status == "corrected":
                    corr_flag = "｜is_correction=true｜【更正后数值·请优先采信】"
                    if fact.previous_value_raw:
                        pu = fact.previous_unit or unit or ""
                        corr_flag += (
                            f"｜previous_value_raw={fact.previous_value_raw}{pu}"
                        )
                s_parts.append(
                    f"[财务{i}] {fact.metric_name} = {val}{unit}｜报告期={fact.report_period}"
                    f"{yoy}{corr_flag}｜status={fact.doc_status or '-'}｜"
                    f"来源：{fact.document_title}（{page}）"
                )
            structured_block = "\n".join(s_parts)
        else:
            structured_block = "（无结构化财务命中）"

        if not contexts:
            background = "（未检索到相关公告切片）"
        else:
            parts: list[str] = []
            for i, ctx in enumerate(contexts, start=1):
                page = f"第{ctx.page_number}页" if ctx.page_number else "页码未知"
                pub = (
                    f"｜发布日={ctx.publish_date.isoformat()}"
                    if ctx.publish_date
                    else ""
                )
                period = f"｜报告期={ctx.report_period}" if ctx.report_period else ""
                parts.append(
                    f"[切片{i}] 来源：{ctx.document_title}（{page}）"
                    f"{pub}{period}｜相似度距离={ctx.distance:.4f}\n{ctx.content}"
                )
            background = "\n\n".join(parts)

        filter_line = ""
        if time_filter and time_filter.kind != "none":
            filter_line = f"【时间约束】本次检索已应用：{time_filter.describe()}\n\n"

        return (
            f"{filter_line}"
            "【结构化财务数据（优先采信；已按匹配度排序，请优先采用靠前条目）】\n"
            f"{structured_block}\n\n"
            "【公告文本切片】\n"
            f"{background}\n\n"
            "【用户问题】\n"
            f"{question}\n\n"
            "【硬性要求】\n"
            "1. 若结构化数据中存在与问题指标同名或高度相近的条目（如问资产总计则用「资产总计」，"
            "不要被「总资产=4.76」这类同比脏数据干扰），必须直接给出该数值。\n"
            "2. 若条目标注 is_correction=true 或含 previous_value_raw，必须采用更正后数值作答，"
            "并在回答末尾单独一行写：【特别提示】该数据已被最新的更正公告覆盖，原值为xxx"
            "（xxx=previous_value_raw，带单位）。此提示强制输出，不得省略。\n"
            "3. 若文本切片中已写明表决票数、会议时间、召开平台等，必须直接引用作答。\n"
            "4. 只有在结构化数据与文本切片都确实没有答案时，才回答「未在知识库中找到相关数据」，"
            "绝对不允许自己编造。\n"
            "5. 有明确依据时，在结尾给出【来源】引用（公告名+页码）。"
        )

    def generate(self, prompt: str) -> str:
        resp = Generation.call(
            model=self.settings.llm_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            result_format="message",
        )
        if resp.status_code != 200:
            raise RuntimeError(
                f"大模型调用失败: status={resp.status_code}, "
                f"code={getattr(resp, 'code', None)}, message={getattr(resp, 'message', None)}"
            )

        try:
            return resp.output.choices[0].message.content.strip()
        except (AttributeError, IndexError, TypeError) as exc:
            raise RuntimeError(f"无法解析大模型返回: {resp}") from exc

    # ------------------------------------------------------------------
    # End-to-end
    # ------------------------------------------------------------------
    def ask(self, question: str, top_k: Optional[int] = None) -> QAResult:
        question = (question or "").strip()
        if not question:
            raise ValueError("问题不能为空")

        time_filter = parse_time_filter(question)
        if not time_filter.metric_keywords:
            time_filter.metric_keywords = extract_metric_keywords(question)
        logger.info("Time filter(raw): %s", time_filter.describe())

        structured_facts: list[StructuredFact] = []
        # 凡财务类问题都查 structured（含 year / 前三季度 / 营业总收入）
        if is_financial_question(question) or time_filter.kind in {
            "latest_financial",
            "report_period",
        }:
            structured_facts = self.query_structured_financials(time_filter)
            structured_facts = rank_structured_facts(question, structured_facts)
            logger.info(
                "Structured facts: %s | period=%s | docs=%s | top=%s",
                len(structured_facts),
                time_filter.report_period,
                time_filter.document_ids,
                [f.metric_name for f in structured_facts[:3]],
            )

        logger.info("Embedding question ...")
        vector = self.embed_query(question)

        k = top_k or self.settings.rag_top_k
        # 叙事/决议类问题略微放大 Top-K，降低漏检
        if any(t in question for t, _ in KEYWORD_HINTS):
            k = max(k, 5)

        logger.info("Retrieving top-%s chunks ...", k)
        contexts = self.retrieve(vector, top_k=k, time_filter=time_filter)
        keyword_hits = self.retrieve_by_keywords(question, limit=3, time_filter=time_filter)
        if keyword_hits:
            contexts = self.merge_chunks(keyword_hits + contexts, [], limit=max(k, 5))
            logger.info("Keyword boost chunks: %s", len(keyword_hits))

        prompt = self.build_prompt(
            question,
            contexts,
            time_filter=time_filter,
            structured_facts=structured_facts,
        )
        logger.info("Calling LLM model=%s ...", self.settings.llm_model)
        answer = self.generate(prompt)

        return QAResult(
            question=question,
            answer=answer,
            contexts=contexts,
            prompt=prompt,
            model=self.settings.llm_model,
            time_filter=time_filter,
            structured_facts=structured_facts,
        )
