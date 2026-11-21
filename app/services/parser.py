"""
PDF parsing pipeline for securities announcements.

Flow:
  1. pdfplumber 读取 PDF（表格 + 正文）
  2. 财务表格清洗入库 → financial_data
  3. 非表格正文切分 → LangChain RecursiveCharacterTextSplitter
  4. DashScope qwen3.7-text-embedding-flash 向量化 → document_chunks
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Iterable, Optional

import dashscope
import pdfplumber
from dashscope import TextEmbedding
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.models.database import (
    EMBEDDING_DIM,
    Company,
    Document,
    DocumentChunk,
    DocumentStatus,
    FinancialData,
)

logger = logging.getLogger(__name__)

# 财务表关键词：命中则视为财务相关表格
FINANCIAL_TABLE_KEYWORDS = (
    "营业收入",
    "营业总收入",
    "营业成本",
    "营业利润",
    "利润总额",
    "净利润",
    "归属于",
    "基本每股收益",
    "稀释每股收益",
    "总资产",
    "资产总计",
    "负债合计",
    "所有者权益",
    "股东权益",
    "经营活动",
    "现金流量",
    "货币资金",
    "应收账款",
    "存货",
    "财务指标",
    "主要会计数据",
    "主要财务指标",
)

# 从行首识别的常见指标名（用于清洗）
METRIC_NAME_PATTERN = re.compile(
    r"^(?P<name>[\u4e00-\u9fffA-Za-z（）()%、\-/]+?)(?=\s|$|[0-9\-（(])"
)

NUMBER_PATTERN = re.compile(
    r"^-?\(?\d{1,3}(?:,\d{3})*(?:\.\d+)?\)?%?$|^-?\d+(?:\.\d+)?%?$"
)


@dataclass
class PageTextBlock:
    page_number: int
    text: str


@dataclass
class ParsedTableRow:
    metric_name: str
    metric_value: Optional[float]
    metric_value_raw: Optional[str]
    unit: Optional[str] = None
    yoy_change: Optional[float] = None
    report_period: Optional[str] = None
    extra_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ParseResult:
    document_id: int
    title: str
    financial_rows: int
    chunks: int
    skipped: bool = False
    message: str = ""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def title_from_filename(path: Path) -> str:
    stem = path.stem
    # 常见格式：贵州茅台：公告标题
    if "：" in stem:
        return stem.split("：", 1)[1].strip() or stem
    if ":" in stem:
        return stem.split(":", 1)[1].strip() or stem
    return stem


_CN_QUARTER_MAP = {
    "一": "1",
    "二": "2",
    "三": "3",
    "四": "4",
    "1": "1",
    "2": "2",
    "3": "3",
    "4": "4",
}

# 更正公告可能对应的原报告类型
_REPORT_DOC_TYPES = ("quarterly_report", "annual_report", "interim_report")


def is_correction_announcement(title: str, text_sample: str = "") -> bool:
    """识别更正公告（标题或正文含「更正公告」/「现更正为」等）。"""
    blob = f"{title}\n{(text_sample or '')[:3000]}"
    if "更正公告" in blob:
        return True
    if "更正" in title and ("报告" in title or "公告" in title):
        return True
    if re.search(r"现更正为|对相关数据更正|更正如下", blob):
        return True
    return False


def infer_doc_type(title: str, text_sample: str = "") -> str:
    if is_correction_announcement(title, text_sample):
        return "correction"
    if "季报" in title or "季度报告" in title:
        return "quarterly_report"
    if "年报" in title or "年度报告" in title:
        return "annual_report"
    if "半年报" in title or "半年度报告" in title:
        return "interim_report"
    if "决议" in title:
        return "board_resolution"
    if "业绩说明会" in title:
        return "earnings_meeting_notice"
    if "更正" in title:
        return "correction"
    return "notice"


def infer_report_period(title: str, text_sample: str = "") -> Optional[str]:
    blob = f"{title}\n{text_sample[:2000]}"
    m = re.search(r"(20\d{2})\s*年\s*第?\s*([一二三四1-4])\s*季度", blob)
    if m:
        year = m.group(1)
        return f"{year}Q{_CN_QUARTER_MAP[m.group(2)]}"
    m = re.search(r"(20\d{2})\s*年\s*半年度", blob)
    if m:
        return f"{m.group(1)}H1"
    m = re.search(r"(20\d{2})\s*年\s*年度报告", blob)
    if m:
        return m.group(1)
    m = re.search(r"(20\d{2})", title)
    if m:
        return m.group(1)
    return None


def extract_correction_target_period(title: str, text_sample: str = "") -> Optional[str]:
    """从更正公告中提取被更正报告的报告期。"""
    blob = f"{title}\n{(text_sample or '')[:4000]}"
    # 关于2026年第三季度报告的更正 / 《2026年第三季度报告》
    m = re.search(
        r"(20\d{2})\s*年\s*第?\s*([一二三四1-4])\s*季度\s*报告",
        blob,
    )
    if m:
        return f"{m.group(1)}Q{_CN_QUARTER_MAP[m.group(2)]}"
    m = re.search(r"(20\d{2})\s*年\s*半年度\s*报告", blob)
    if m:
        return f"{m.group(1)}H1"
    m = re.search(r"(20\d{2})\s*年\s*年度报告", blob)
    if m:
        return m.group(1)
    return infer_report_period(title, text_sample)


def extract_correction_metric_rows(
    text: str,
    default_period: Optional[str],
) -> list[ParsedTableRow]:
    """
    从更正公告正文解析「原值 / 更正后」指标。

    例：
      原报告中“归属于上市公司股东的净利润”为：66,898,804,746.17元。
      现更正为：66,898,800,000.00元
    """
    if not text:
        return []

    rows: list[ParsedTableRow] = []
    # 允许跨行：原报告中…为：数字 … 现更正为：数字
    pattern = re.compile(
        r"原报告中\s*[「“\"]?\s*(?P<name>[^」”\"为：:]{2,64}?)\s*[」”\"]?\s*为\s*[：:]\s*"
        r"(?P<old>-?[\d,，]+(?:\.\d+)?)\s*(?P<old_unit>元|万元|亿元)?\s*[。．.\s]*"
        r".{0,80}?"
        r"现更正为\s*[：:]\s*(?P<new>-?[\d,，]+(?:\.\d+)?)\s*(?P<new_unit>元|万元|亿元)?",
        re.S,
    )
    for m in pattern.finditer(text):
        name = re.sub(r"\s+", "", m.group("name")).strip("：:，,。.")
        old_raw = m.group("old").replace("，", ",")
        new_raw = m.group("new").replace("，", ",")
        unit = m.group("new_unit") or m.group("old_unit") or "元"
        rows.append(
            ParsedTableRow(
                metric_name=name[:128],
                metric_value=parse_number(new_raw),
                metric_value_raw=new_raw,
                unit=unit,
                report_period=default_period or "unknown",
                extra_metadata={
                    "source": "correction_announcement",
                    "is_correction": True,
                    "previous_value_raw": old_raw,
                    "previous_value": parse_number(old_raw),
                    "previous_unit": m.group("old_unit") or unit,
                },
            )
        )
    return rows


def find_original_documents(
    session: Session,
    company_id: int,
    report_period: Optional[str],
) -> list[Document]:
    """查找同公司、同报告期、尚未失效的原报告（非更正公告）。"""
    q = (
        session.query(Document)
        .filter(Document.company_id == company_id)
        .filter(Document.status != DocumentStatus.SUPERSEDED)
        .filter(Document.status != DocumentStatus.CORRECTED)
        .filter(~Document.title.contains("更正"))
    )
    if report_period:
        q = q.filter(Document.report_period == report_period)
    # 优先财报类；若无类型限制则仍按报告期匹配
    candidates = q.order_by(Document.id.asc()).all()
    preferred = [
        d
        for d in candidates
        if (d.doc_type in _REPORT_DOC_TYPES)
        or ("季度报告" in (d.title or ""))
        or ("年度报告" in (d.title or ""))
        or ("半年度报告" in (d.title or ""))
    ]
    return preferred or candidates


def supersede_original_documents(
    session: Session,
    correction_doc: Document,
    originals: list[Document],
) -> list[int]:
    """将原报告标记为 superseded，并挂上 original_doc_id。"""
    superseded_ids: list[int] = []
    primary_id: Optional[int] = None
    for orig in originals:
        if orig.id == correction_doc.id:
            continue
        orig.status = DocumentStatus.SUPERSEDED
        meta = dict(orig.extra_metadata or {})
        meta["superseded_by"] = correction_doc.id
        meta["superseded_by_title"] = correction_doc.title
        orig.extra_metadata = meta
        superseded_ids.append(orig.id)
        if primary_id is None:
            primary_id = orig.id
        logger.info(
            "更正链：原公告 id=%s (%s) → SUPERSEDED，由更正公告 id=%s 覆盖",
            orig.id,
            orig.title,
            correction_doc.id,
        )
    if primary_id is not None:
        correction_doc.original_doc_id = primary_id
    session.flush()
    return superseded_ids


def infer_publish_date(title: str, text_sample: str = "") -> Optional[date]:
    blob = f"{title}\n{text_sample[:3000]}"
    m = re.search(r"(20\d{2})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日", blob)
    if m:
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return None
    return None


def clean_cell(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).replace("\n", "").replace("\r", "").strip()
    text = re.sub(r"\s+", "", text)
    return text


def parse_number(raw: str) -> Optional[float]:
    if not raw:
        return None
    s = raw.strip().replace(",", "").replace("，", "").replace(" ", "")
    # 会计括号负数
    neg = False
    if s.startswith("(") and s.endswith(")"):
        neg = True
        s = s[1:-1]
    if s.startswith("（") and s.endswith("）"):
        neg = True
        s = s[1:-1]
    s = s.replace("%", "")
    try:
        val = float(s)
        return -val if neg else val
    except ValueError:
        return None


def looks_like_number(cell: str) -> bool:
    if not cell:
        return False
    c = cell.replace(",", "").replace("，", "").replace(" ", "")
    return bool(NUMBER_PATTERN.match(c)) or parse_number(c) is not None


def is_financial_table(table: list[list[Any]]) -> bool:
    flat = " ".join(clean_cell(c) for row in table for c in (row or []))
    return any(kw in flat for kw in FINANCIAL_TABLE_KEYWORDS)


def detect_unit(text: str) -> Optional[str]:
    for unit in ("亿元", "万元", "千元", "元"):
        if unit in text:
            return unit
    return None


def extract_table_rows(
    table: list[list[Any]],
    default_period: Optional[str],
    page_number: int,
) -> list[ParsedTableRow]:
    """将二维表格清洗为指标行。"""
    if not table:
        return []

    normalized: list[list[str]] = []
    for row in table:
        if row is None:
            continue
        cells = [clean_cell(c) for c in row]
        if any(cells):
            normalized.append(cells)

    if len(normalized) < 2:
        return []

    header_blob = " ".join(normalized[0])
    unit = detect_unit(header_blob) or detect_unit(" ".join(" ".join(r) for r in normalized[:3]))

    # 定位数值列：优先取最后一列像数字的列
    value_col = None
    yoy_col = None
    sample_rows = normalized[1:6]
    col_count = max(len(r) for r in normalized)
    for col_idx in range(col_count - 1, 0, -1):
        hits = sum(1 for r in sample_rows if col_idx < len(r) and looks_like_number(r[col_idx]))
        if hits >= max(1, len(sample_rows) // 2):
            value_col = col_idx
            break
    if value_col is None:
        value_col = col_count - 1

    # 同比列（若存在）
    for idx, cell in enumerate(normalized[0]):
        if any(k in cell for k in ("同比", "增减", "变动")):
            yoy_col = idx
            break

    period = default_period
    # 表头中的期间提示
    period_in_header = infer_report_period(header_blob)
    if period_in_header:
        period = period_in_header

    results: list[ParsedTableRow] = []
    for row in normalized[1:]:
        if not row:
            continue
        name = row[0] if row else ""
        # 合并前两列作为指标名（部分表把指标拆成两列）
        if len(row) > 2 and not looks_like_number(row[1]) and not looks_like_number(name):
            maybe = name + row[1]
            if any(kw in maybe for kw in FINANCIAL_TABLE_KEYWORDS) or len(name) <= 2:
                name = maybe

        name = re.sub(r"\s+", "", name)
        if not name or looks_like_number(name):
            continue
        # 跳过纯表头重复行
        if name in ("项目", "科目", "指标", "项目名称"):
            continue

        raw_val = row[value_col] if value_col < len(row) else ""
        if not looks_like_number(raw_val):
            # 退而求其次：找行内最后一个数字
            raw_val = ""
            for cell in reversed(row[1:]):
                if looks_like_number(cell):
                    raw_val = cell
                    break
        if not raw_val:
            continue

        yoy = None
        if yoy_col is not None and yoy_col < len(row) and row[yoy_col]:
            yoy_raw = row[yoy_col].replace("%", "")
            yoy_num = parse_number(yoy_raw)
            if yoy_num is not None:
                # 原表多为百分比数值，如 15.2 → 0.152
                yoy = yoy_num / 100.0 if abs(yoy_num) > 1 else yoy_num

        results.append(
            ParsedTableRow(
                metric_name=name[:128],
                metric_value=parse_number(raw_val),
                metric_value_raw=raw_val[:128],
                unit=unit,
                yoy_change=yoy,
                report_period=period or "unknown",
                extra_metadata={"page_number": page_number, "source": "pdf_table"},
            )
        )
    return results


def extract_non_table_text(page: pdfplumber.page.Page) -> str:
    """提取页面中非表格区域的正文。"""
    tables = page.find_tables() or []
    if not tables:
        return (page.extract_text() or "").strip()

    # 用字符过滤：落在任意表格 bbox 内的字符丢弃
    bboxes = [t.bbox for t in tables]

    def in_table(x0: float, top: float, x1: float, bottom: float) -> bool:
        cx = (x0 + x1) / 2
        cy = (top + bottom) / 2
        for bx0, btop, bx1, bbottom in bboxes:
            if bx0 <= cx <= bx1 and btop <= cy <= bbottom:
                return True
        return False

    chars = page.chars or []
    kept = [c for c in chars if not in_table(c["x0"], c["top"], c["x1"], c["bottom"])]
    if not kept:
        return ""

    # 简单按阅读顺序拼接
    kept.sort(key=lambda c: (round(c["top"], 1), c["x0"]))
    lines: list[str] = []
    current_top = None
    buf: list[str] = []
    for c in kept:
        top = round(c["top"], 1)
        if current_top is None:
            current_top = top
        if abs(top - current_top) > 3:
            lines.append("".join(buf))
            buf = [c.get("text", "")]
            current_top = top
        else:
            buf.append(c.get("text", ""))
    if buf:
        lines.append("".join(buf))

    text = "\n".join(line.strip() for line in lines if line.strip())
    return text.strip()


def parse_pdf_pages(pdf_path: Path) -> tuple[list[PageTextBlock], list[ParsedTableRow], int, str]:
    """返回：正文块列表、财务行、页数、全文样例（用于元数据推断）。"""
    page_blocks: list[PageTextBlock] = []
    financial_rows: list[ParsedTableRow] = []
    sample_parts: list[str] = []

    with pdfplumber.open(pdf_path) as pdf:
        page_count = len(pdf.pages)
        # 先扫一遍拿样例文本推断报告期
        for page in pdf.pages[:3]:
            sample_parts.append(page.extract_text() or "")
        sample = "\n".join(sample_parts)
        default_period = infer_report_period(pdf_path.stem, sample)

        for i, page in enumerate(pdf.pages, start=1):
            # 表格
            raw_tables = page.extract_tables() or []
            for table in raw_tables:
                if not table or not is_financial_table(table):
                    continue
                financial_rows.extend(extract_table_rows(table, default_period, i))

            # 非表格正文
            body = extract_non_table_text(page)
            if body:
                page_blocks.append(PageTextBlock(page_number=i, text=body))

    return page_blocks, financial_rows, page_count, "\n".join(sample_parts)


def split_pages_to_chunks(
    page_blocks: list[PageTextBlock],
    chunk_size: int,
    chunk_overlap: int,
) -> list[dict[str, Any]]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", "；", " ", ""],
    )
    chunks: list[dict[str, Any]] = []
    global_idx = 0
    for block in page_blocks:
        pieces = splitter.split_text(block.text)
        for piece in pieces:
            piece = piece.strip()
            if not piece:
                continue
            chunks.append(
                {
                    "chunk_index": global_idx,
                    "content": piece,
                    "page_number": block.page_number,
                    "token_count": len(piece),
                }
            )
            global_idx += 1
    return chunks


def embed_texts(
    texts: list[str],
    api_key: str,
    model: str,
    batch_size: int,
    dimension: int,
) -> list[list[float]]:
    """调用 DashScope qwen3.7-text-embedding-flash，按批返回向量。"""
    if not texts:
        return []
    if not api_key:
        raise RuntimeError("DASHSCOPE_API_KEY 未配置，请写入 .env")

    dashscope.api_key = api_key
    vectors: list[list[float]] = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        resp = TextEmbedding.call(
            model=model,
            input=batch,
            dimension=dimension,
        )
        if resp.status_code != 200:
            raise RuntimeError(
                f"DashScope embedding 失败: status={resp.status_code}, "
                f"code={getattr(resp, 'code', None)}, message={getattr(resp, 'message', None)}"
            )

        # output.embeddings: [{embedding: [...], text_index: n}, ...]
        embeddings = resp.output.get("embeddings") or []
        embeddings = sorted(embeddings, key=lambda x: x.get("text_index", 0))
        if len(embeddings) != len(batch):
            raise RuntimeError(
                f"Embedding 数量不匹配: expect={len(batch)}, got={len(embeddings)}"
            )
        for item in embeddings:
            vec = item["embedding"]
            if len(vec) != dimension:
                raise RuntimeError(
                    f"向量维度不匹配: expect={dimension}, got={len(vec)}"
                )
            vectors.append(vec)

    return vectors


def get_or_create_moutai(session: Session) -> Company:
    company = session.query(Company).filter_by(stock_code="600519").one_or_none()
    if company:
        return company
    company = Company(
        stock_code="600519",
        name="贵州茅台酒股份有限公司",
        short_name="贵州茅台",
        exchange="SSE",
        industry="白酒",
        listing_date=date(2001, 8, 27),
        is_active=True,
    )
    session.add(company)
    session.flush()
    return company


def persist_document(
    session: Session,
    company: Company,
    pdf_path: Path,
    file_hash: str,
    title: str,
    page_count: int,
    report_period: Optional[str],
    publish_date: Optional[date],
    relative_path: str,
    *,
    is_correction: bool = False,
    text_sample: str = "",
    extra_metadata: Optional[dict[str, Any]] = None,
) -> Document:
    status = (
        DocumentStatus.CORRECTED
        if is_correction or is_correction_announcement(title, text_sample)
        else DocumentStatus.ORIGINAL
    )
    meta = {"source_filename": pdf_path.name}
    if extra_metadata:
        meta.update(extra_metadata)
    doc = Document(
        company_id=company.id,
        title=title,
        doc_type=infer_doc_type(title, text_sample),
        publish_date=publish_date,
        report_period=report_period,
        status=status,
        original_doc_id=None,
        file_path=relative_path,
        file_hash=file_hash,
        page_count=page_count,
        raw_text_extracted=True,
        extra_metadata=meta,
    )
    session.add(doc)
    session.flush()
    return doc


class PDFParseService:
    """编排：解析 PDF → 入库 → 向量化。"""

    def __init__(self, session: Session, settings: Optional[Settings] = None):
        self.session = session
        self.settings = settings or get_settings()

    def process_file(self, pdf_path: Path) -> ParseResult:
        pdf_path = pdf_path.resolve()
        if not pdf_path.exists():
            raise FileNotFoundError(pdf_path)

        file_hash = sha256_file(pdf_path)
        existing = (
            self.session.query(Document).filter_by(file_hash=file_hash).one_or_none()
        )
        if existing:
            return ParseResult(
                document_id=existing.id,
                title=existing.title,
                financial_rows=0,
                chunks=0,
                skipped=True,
                message="已存在相同文件哈希，跳过",
            )

        title = title_from_filename(pdf_path)
        page_blocks, financial_rows, page_count, sample = parse_pdf_pages(pdf_path)
        full_text = "\n".join(b.text for b in page_blocks) if page_blocks else sample

        is_correction = is_correction_announcement(title, sample)
        if is_correction:
            report_period = extract_correction_target_period(title, sample)
        else:
            report_period = infer_report_period(title, sample)
        publish_date = infer_publish_date(title, sample)

        # 更正公告：从正文抽取「原值→更正值」
        correction_rows: list[ParsedTableRow] = []
        if is_correction:
            correction_rows = extract_correction_metric_rows(full_text or sample, report_period)
            if correction_rows:
                financial_rows = correction_rows + list(financial_rows)
                logger.info(
                    "更正公告解析到 %s 条更正指标，目标报告期=%s",
                    len(correction_rows),
                    report_period,
                )

        # 补全财务行的默认报告期
        for row in financial_rows:
            if not row.report_period or row.report_period == "unknown":
                row.report_period = report_period or "unknown"

        try:
            relative = str(pdf_path.relative_to(self.settings.raw_pdfs_dir.parent.parent))
        except ValueError:
            relative = str(pdf_path)

        company = get_or_create_moutai(self.session)
        document = persist_document(
            self.session,
            company,
            pdf_path,
            file_hash,
            title,
            page_count,
            report_period,
            publish_date,
            relative_path=relative.replace("\\", "/"),
            is_correction=is_correction,
            text_sample=sample,
            extra_metadata={
                "is_correction": is_correction,
                "correction_target_period": report_period if is_correction else None,
            },
        )

        # 更正链：把同报告期原公告标为 SUPERSEDED，并自关联
        superseded_ids: list[int] = []
        if is_correction and report_period:
            originals = find_original_documents(
                self.session, company.id, report_period
            )
            superseded_ids = supersede_original_documents(
                self.session, document, originals
            )
            meta = dict(document.extra_metadata or {})
            meta["superseded_original_ids"] = superseded_ids
            document.extra_metadata = meta

        # --- financial_data ---
        fin_count = 0
        seen_keys: set[tuple] = set()
        for row in financial_rows:
            key = (document.id, row.report_period, row.metric_name)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            self.session.add(
                FinancialData(
                    company_id=company.id,
                    document_id=document.id,
                    report_period=row.report_period or "unknown",
                    metric_name=row.metric_name,
                    metric_value=row.metric_value,
                    metric_value_raw=row.metric_value_raw,
                    unit=row.unit,
                    currency="CNY",
                    yoy_change=row.yoy_change,
                    extra_metadata=row.extra_metadata,
                )
            )
            fin_count += 1

        # --- chunks + embeddings ---
        chunk_dicts = split_pages_to_chunks(
            page_blocks,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        texts = [c["content"] for c in chunk_dicts]
        vectors = embed_texts(
            texts,
            api_key=self.settings.dashscope_api_key,
            model=self.settings.embedding_model,
            batch_size=self.settings.embedding_batch_size,
            dimension=self.settings.embedding_dim or EMBEDDING_DIM,
        )

        for chunk, vector in zip(chunk_dicts, vectors):
            self.session.add(
                DocumentChunk(
                    document_id=document.id,
                    chunk_index=chunk["chunk_index"],
                    content=chunk["content"],
                    token_count=chunk["token_count"],
                    embedding=vector,
                    page_number=chunk["page_number"],
                    section_title=None,
                    extra_metadata={
                        "document_title": title,
                        "file_name": pdf_path.name,
                        "page_number": chunk["page_number"],
                        "report_period": report_period,
                        "stock_code": company.stock_code,
                        "is_correction": is_correction,
                        "document_status": (
                            DocumentStatus.CORRECTED.value
                            if is_correction
                            else DocumentStatus.ORIGINAL.value
                        ),
                    },
                )
            )

        self.session.commit()
        msg = "ok"
        if is_correction:
            msg = (
                f"更正公告已入库；已将原公告 {superseded_ids or '[]'} "
                f"标记为 superseded；报告期={report_period}"
            )
        return ParseResult(
            document_id=document.id,
            title=title,
            financial_rows=fin_count,
            chunks=len(chunk_dicts),
            skipped=False,
            message=msg,
        )

    def process_directory(self, directory: Optional[Path] = None) -> list[ParseResult]:
        directory = directory or self.settings.raw_pdfs_dir
        pdfs = sorted(directory.glob("*.pdf"))
        # 更正公告放最后处理，确保能挂到已入库的原报告
        pdfs = sorted(
            pdfs,
            key=lambda p: (
                1 if ("更正" in p.stem or "更正" in p.name) else 0,
                p.name,
            ),
        )
        if not pdfs:
            logger.warning("目录中没有 PDF: %s", directory)
            return []

        results: list[ParseResult] = []
        for pdf in pdfs:
            logger.info("解析中: %s", pdf.name)
            try:
                result = self.process_file(pdf)
                results.append(result)
                logger.info(
                    "完成: %s | doc_id=%s | financial=%s | chunks=%s | skipped=%s | %s",
                    pdf.name,
                    result.document_id,
                    result.financial_rows,
                    result.chunks,
                    result.skipped,
                    result.message,
                )
            except Exception:
                self.session.rollback()
                logger.exception("解析失败: %s", pdf.name)
                raise
        return results


def iter_pdf_files(directory: Path) -> Iterable[Path]:
    yield from sorted(directory.glob("*.pdf"))
