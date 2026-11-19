"""
SQLAlchemy ORM models for the Securities RAG System.

Tables:
  - Company: listed company master data
  - Document: announcement / filing metadata (supports correction linkage)
  - FinancialData: structured financial metrics extracted from documents
  - DocumentChunk: text chunks with vector embeddings for RAG retrieval
"""

from __future__ import annotations

import enum
from datetime import date, datetime
from typing import List, Optional

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    Boolean,
    Date,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


# ---------------------------------------------------------------------------
# Embedding dimension for DashScope qwen3.7-text-embedding-flash (default 1024)
# Change this if you switch embedding models / dimension.
# ---------------------------------------------------------------------------
EMBEDDING_DIM = 1024


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""

    pass


class DocumentStatus(str, enum.Enum):
    """Distinguish original filings from corrections / amendments."""

    ORIGINAL = "original"  # 原始公告
    CORRECTED = "corrected"  # 更正后公告
    SUPERSEDED = "superseded"  # 已被更正替代的旧公告


class Company(Base):
    """上市公司基本信息."""

    __tablename__ = "companies"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    stock_code: Mapped[str] = mapped_column(
        String(16), unique=True, nullable=False, index=True, comment="证券代码，如 600519"
    )
    name: Mapped[str] = mapped_column(String(128), nullable=False, comment="公司全称")
    short_name: Mapped[Optional[str]] = mapped_column(
        String(64), nullable=True, comment="公司简称，如 贵州茅台"
    )
    exchange: Mapped[Optional[str]] = mapped_column(
        String(32), nullable=True, comment="交易所，如 SSE / SZSE"
    )
    industry: Mapped[Optional[str]] = mapped_column(String(128), nullable=True, comment="所属行业")
    listing_date: Mapped[Optional[date]] = mapped_column(Date, nullable=True, comment="上市日期")
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    documents: Mapped[List["Document"]] = relationship(
        "Document", back_populates="company", cascade="all, delete-orphan"
    )
    financial_records: Mapped[List["FinancialData"]] = relationship(
        "FinancialData", back_populates="company", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<Company(id={self.id}, stock_code={self.stock_code!r}, name={self.name!r})>"


class Document(Base):
    """公告 / 财报主表.

    status + original_doc_id 用于处理「原始公告 vs 更正公告」：
      - 原始公告: status=ORIGINAL, original_doc_id=NULL
      - 更正公告: status=CORRECTED, original_doc_id=指向被更正的原始公告
      - 被替代旧公告: status=SUPERSEDED
    """

    __tablename__ = "documents"
    __table_args__ = (
        Index("ix_documents_company_publish", "company_id", "publish_date"),
        Index("ix_documents_status", "status"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    company_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("companies.id", ondelete="CASCADE"), nullable=False, index=True
    )

    title: Mapped[str] = mapped_column(String(512), nullable=False, comment="公告标题")
    doc_type: Mapped[Optional[str]] = mapped_column(
        String(64),
        nullable=True,
        index=True,
        comment="公告类型，如 annual_report / interim_report / notice",
    )
    publish_date: Mapped[Optional[date]] = mapped_column(Date, nullable=True, index=True)
    report_period: Mapped[Optional[str]] = mapped_column(
        String(32), nullable=True, comment="报告期，如 2023 / 2023H1 / 2023Q3"
    )

    # 原始 / 更正区分
    status: Mapped[DocumentStatus] = mapped_column(
        Enum(
            DocumentStatus,
            name="document_status",
            values_callable=lambda x: [e.value for e in x],
        ),
        default=DocumentStatus.ORIGINAL,
        nullable=False,
        comment="original | corrected | superseded",
    )
    original_doc_id: Mapped[Optional[int]] = mapped_column(
        Integer,
        ForeignKey("documents.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
        comment="更正公告指向的原始公告 ID（自关联）",
    )

    file_path: Mapped[Optional[str]] = mapped_column(
        String(1024), nullable=True, comment="本地 PDF 路径，相对 data/raw_pdfs/"
    )
    file_hash: Mapped[Optional[str]] = mapped_column(
        String(64), nullable=True, unique=True, comment="文件 SHA256，用于去重"
    )
    source_url: Mapped[Optional[str]] = mapped_column(String(1024), nullable=True)
    page_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    raw_text_extracted: Mapped[bool] = mapped_column(
        Boolean, default=False, nullable=False, comment="是否已完成文本抽取"
    )
    extra_metadata: Mapped[Optional[dict]] = mapped_column(
        JSONB, nullable=True, comment="扩展元数据"
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    # Relationships
    company: Mapped["Company"] = relationship("Company", back_populates="documents")
    original_document: Mapped[Optional["Document"]] = relationship(
        "Document",
        remote_side="Document.id",
        foreign_keys=[original_doc_id],
        back_populates="corrections",
    )
    corrections: Mapped[List["Document"]] = relationship(
        "Document",
        foreign_keys=[original_doc_id],
        back_populates="original_document",
    )
    financial_records: Mapped[List["FinancialData"]] = relationship(
        "FinancialData", back_populates="document", cascade="all, delete-orphan"
    )
    chunks: Mapped[List["DocumentChunk"]] = relationship(
        "DocumentChunk", back_populates="document", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return (
            f"<Document(id={self.id}, title={self.title!r}, "
            f"status={self.status.value}, original_doc_id={self.original_doc_id})>"
        )


class FinancialData(Base):
    """从公告中抽取的结构化财务指标."""

    __tablename__ = "financial_data"
    __table_args__ = (
        UniqueConstraint(
            "company_id",
            "report_period",
            "metric_name",
            "document_id",
            name="uq_financial_metric_per_doc",
        ),
        Index("ix_financial_company_period", "company_id", "report_period"),
        Index("ix_financial_metric_name", "metric_name"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    company_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("companies.id", ondelete="CASCADE"), nullable=False, index=True
    )
    document_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True
    )

    report_period: Mapped[str] = mapped_column(
        String(32), nullable=False, comment="报告期，如 2023 / 2023H1"
    )
    metric_name: Mapped[str] = mapped_column(
        String(128), nullable=False, comment="指标名称，如 营业收入 / 净利润"
    )
    metric_value: Mapped[Optional[float]] = mapped_column(
        Numeric(20, 4), nullable=True, comment="指标数值"
    )
    metric_value_raw: Mapped[Optional[str]] = mapped_column(
        String(128), nullable=True, comment="原文中的原始数值字符串"
    )
    unit: Mapped[Optional[str]] = mapped_column(
        String(32), nullable=True, comment="单位，如 元 / 万元 / 亿元"
    )
    currency: Mapped[Optional[str]] = mapped_column(
        String(16), nullable=True, default="CNY", comment="币种"
    )
    yoy_change: Mapped[Optional[float]] = mapped_column(
        Float, nullable=True, comment="同比变动比例（小数，如 0.15 表示 +15%）"
    )
    extra_metadata: Mapped[Optional[dict]] = mapped_column(JSONB, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    company: Mapped["Company"] = relationship("Company", back_populates="financial_records")
    document: Mapped["Document"] = relationship("Document", back_populates="financial_records")

    def __repr__(self) -> str:
        return (
            f"<FinancialData(id={self.id}, metric={self.metric_name!r}, "
            f"period={self.report_period!r}, value={self.metric_value})>"
        )


class DocumentChunk(Base):
    """公告文本切片 + 向量嵌入，供 RAG 检索使用."""

    __tablename__ = "document_chunks"
    __table_args__ = (
        UniqueConstraint("document_id", "chunk_index", name="uq_document_chunk_index"),
        Index("ix_chunks_document_id", "document_id"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    document_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )

    chunk_index: Mapped[int] = mapped_column(
        Integer, nullable=False, comment="同一文档内的切片序号，从 0 开始"
    )
    content: Mapped[str] = mapped_column(Text, nullable=False, comment="切片文本内容")
    token_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    # pgvector 向量字段（千问 flash 默认 1024 维，不支持自定义维度）
    embedding = mapped_column(
        Vector(1024),
        nullable=True,
        comment="文本嵌入向量，维度=1024",
    )

    page_number: Mapped[Optional[int]] = mapped_column(
        Integer, nullable=True, comment="对应 PDF 页码（如可定位）"
    )
    section_title: Mapped[Optional[str]] = mapped_column(
        String(256), nullable=True, comment="所属章节标题"
    )
    extra_metadata: Mapped[Optional[dict]] = mapped_column(JSONB, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    document: Mapped["Document"] = relationship("Document", back_populates="chunks")

    def __repr__(self) -> str:
        preview = (self.content[:40] + "…") if self.content and len(self.content) > 40 else self.content
        return (
            f"<DocumentChunk(id={self.id}, doc={self.document_id}, "
            f"idx={self.chunk_index}, content={preview!r})>"
        )


# ---------------------------------------------------------------------------
# Engine / Session helpers (optional convenience for app bootstrap)
# ---------------------------------------------------------------------------
def get_engine(database_url: str, echo: bool = False):
    """Create a SQLAlchemy engine from a database URL."""
    from sqlalchemy import create_engine

    return create_engine(database_url, echo=echo, pool_pre_ping=True)


def init_db(database_url: str, echo: bool = False) -> None:
    """Create all tables. Ensure pgvector extension is enabled first."""
    engine = get_engine(database_url, echo=echo)
    with engine.begin() as conn:
        conn.execute(__import__("sqlalchemy").text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.create_all(bind=engine)
