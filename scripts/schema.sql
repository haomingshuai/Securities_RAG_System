-- Securities RAG System — Supabase / PostgreSQL 建表脚本
-- 在 SQL Editor 中整段执行即可。

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS companies (
    id SERIAL PRIMARY KEY,
    stock_code VARCHAR(16) NOT NULL UNIQUE,
    name VARCHAR(128) NOT NULL,
    short_name VARCHAR(64),
    exchange VARCHAR(32),
    industry VARCHAR(128),
    listing_date DATE,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS ix_companies_stock_code ON companies (stock_code);

DO $$ BEGIN
    CREATE TYPE documentstatus AS ENUM ('original', 'corrected', 'superseded');
EXCEPTION WHEN duplicate_object THEN NULL;
END $$;

CREATE TABLE IF NOT EXISTS documents (
    id SERIAL PRIMARY KEY,
    company_id INTEGER NOT NULL REFERENCES companies(id) ON DELETE CASCADE,
    title VARCHAR(512) NOT NULL,
    doc_type VARCHAR(64),
    publish_date DATE,
    report_period VARCHAR(32),
    source_url TEXT,
    file_path TEXT,
    file_hash VARCHAR(128),
    status documentstatus NOT NULL DEFAULT 'original',
    original_doc_id INTEGER REFERENCES documents(id) ON DELETE SET NULL,
    page_count INTEGER,
    raw_text TEXT,
    extra_metadata JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS ix_documents_company_id ON documents (company_id);
CREATE INDEX IF NOT EXISTS ix_documents_status ON documents (status);
CREATE INDEX IF NOT EXISTS ix_documents_company_publish ON documents (company_id, publish_date);

CREATE TABLE IF NOT EXISTS financial_data (
    id SERIAL PRIMARY KEY,
    company_id INTEGER NOT NULL REFERENCES companies(id) ON DELETE CASCADE,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    report_period VARCHAR(32),
    metric_name VARCHAR(256) NOT NULL,
    metric_value DOUBLE PRECISION,
    metric_value_raw VARCHAR(128),
    unit VARCHAR(64),
    yoy_change DOUBLE PRECISION,
    page_number INTEGER,
    extra_metadata JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS ix_financial_data_company_id ON financial_data (company_id);
CREATE INDEX IF NOT EXISTS ix_financial_data_document_id ON financial_data (document_id);
CREATE INDEX IF NOT EXISTS ix_financial_data_period_metric ON financial_data (report_period, metric_name);

CREATE TABLE IF NOT EXISTS document_chunks (
    id SERIAL PRIMARY KEY,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    content TEXT NOT NULL,
    page_number INTEGER,
    token_count INTEGER,
    embedding vector(1024),
    extra_metadata JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS ix_document_chunks_document_id ON document_chunks (document_id);
CREATE INDEX IF NOT EXISTS ix_document_chunks_embedding
    ON document_chunks USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);
