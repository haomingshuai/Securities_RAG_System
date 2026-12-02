# Securities RAG System

> 面向金融研报与上市公司公告的高精准问答系统：用「结构化财务检索 + 向量语义检索 + 时间感知路由」解决研报场景里最痛的三类问题——**数字不准、时间含糊、模型乱编**。

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-pgvector-336791.svg)](https://github.com/pgvector/pgvector)
[![DashScope](https://img.shields.io/badge/LLM-Qwen%20(DashScope)-ff6a00.svg)](https://bailian.console.aliyun.com/)
[![Eval](https://img.shields.io/badge/Eval-Numeric%20100%25%20%7C%20Anti--Hallucination%20100%25%20%7C%20Time%20100%25-brightgreen.svg)](#评估结果)

---

## 项目简介

在证券研究与投研助理场景中，传统纯向量 RAG 常会踩坑：

- 把「同比变动」当成「绝对金额」
- 问「最新净利润」却翻出过期公告
- 知识库没有依据时仍一本正经地编造数字

**Securities RAG System** 针对上述痛点重新设计检索链路：对财务数值走结构化表（近似 Text2SQL），对叙事类公告走 pgvector 语义检索，并对「最新 / 去年 / 2026Q3」等时间表达做路由过滤；生成阶段强制页码引用，找不到依据就明确拒答。

当前以贵州茅台（600519）公告为样例语料（季报、业绩说明会、董事会决议），端到端评估达到：

| 指标 | 结果 |
|------|------|
| **数值准确率** | **15/15 = 100%** |
| **防幻觉成功率** | **4/4 = 100%** |
| **时间过滤正确率** | **9/9 = 100%** |
| 检索类型命中率 | 18/20 = 90% |
| 测试集规模 | 20 条真实问句 |

> 评估报告：`data/evaluation/report_20261119_155238.md`

---

## 核心技术亮点

### 1. 混合检索架构（Structured Text2SQL + Unstructured Vector Search）

| 路径 | 适用问题 | 实现 |
|------|----------|------|
| **结构化检索** | 净利润、营收、资产总计、ROE、EPS… | 查询 `financial_data`，按报告期与指标名匹配，并做脏数据重排 |
| **向量检索** | 业绩说明会时间/平台、董事会表决、章程修订… | `document_chunks.embedding <=> query` 余弦距离 Top-K |
| **关键词补召回** | 表决、议案、章程等短句易漏检场景 | `ILIKE` 补检后与向量结果合并 |

财务类问题优先采信结构化命中；叙事类问题以向量 + 关键词为主。

### 2. 时间感知路由

从自然语言中解析时间意图，并转化为数据库过滤条件：

- 「最新净利润 / 最新财务数据」→ 查 `financial_data` 最新报告期（如 `2026Q3`），并锁定对应季报文档
- 「2026年第三季度 / 2026Q3 / 三季报」→ `report_period = 2026Q3`
- 「前三季度」→ 按年份累计口径检索（兼容 `period=2026`）
- 「去年 / 今年」→ 年份窗口过滤
- 非财务「最新」→ 优先最新季报/年报，否则近 180 天

### 3. 严格防幻觉 + 强制页码引用

- System / User Prompt 双重约束：无依据则回答「未在知识库中找到相关数据」
- 有明确结构化命中或切片事实时，**禁止无故拒答**
- 答案末尾统一输出：`【来源】公告名（第X页）`
- Streamlit 前端对引用来源做高亮，并可展开原文切片

### 4. 面向金融表格的入库流水线

- `pdfplumber` 抽取表格与非表正文
- LangChain `RecursiveCharacterTextSplitter`（chunk≈500，overlap≈50）
- 阿里云百炼 `qwen3.7-text-embedding-flash` → 1024 维向量写入 pgvector

---

## 评估结果

基于 `data/evaluation/test_cases.csv`（20 题：数值 / 时间 / 向量叙事 / 防幻觉）自动评测：

```text
============================================================
 RAG 评估结果
============================================================
 用例数             : 20
 数值准确率         : 15/15 = 100.0%
 防幻觉成功率       : 4/4   = 100.0%
 时间过滤正确率     : 9/9   = 100.0%
 检索类型命中率     : 18/20 = 90.0%
============================================================
```

重跑评估：

```bash
python scripts/evaluate.py
# 可选：启用千问裁判
python scripts/evaluate.py --llm-judge
```

---

## 系统架构

```mermaid
flowchart TB
    subgraph Ingest["① 文档入库"]
        PDF["PDF 公告<br/>data/raw_pdfs/"] --> Parser["parser.py<br/>pdfplumber + 表格清洗"]
        Parser --> FD["financial_data<br/>结构化指标"]
        Parser --> Split["RecursiveCharacterTextSplitter"]
        Split --> Emb["DashScope Embedding<br/>qwen3.7-text-embedding-flash<br/>dim=1024"]
        Emb --> Chunks["document_chunks<br/>+ pgvector"]
        Parser --> Docs["documents / companies"]
    end

    subgraph Query["② 问答推理"]
        Q["用户问题"] --> Router["时间 / 意图路由<br/>qa_engine.parse_time_filter"]
        Router -->|财务数值| SQL["Structured Lookup<br/>financial_data"]
        Router -->|叙事 / 决议| Vec["Vector Search<br/>embedding <=> query"]
        Router --> KW["Keyword Boost<br/>表决 / 章程 / 路演…"]
        SQL --> Prompt["Prompt 组装<br/>结构化优先 + 切片上下文"]
        Vec --> Prompt
        KW --> Prompt
        Prompt --> LLM["Qwen LLM<br/>qwen-plus / qwen-max"]
        LLM --> Ans["答案 + 【来源】页码引用<br/>无依据则拒答"]
    end

    subgraph UI["③ 交互层"]
        Ans --> Web["Streamlit app_web.py"]
        Ans --> CLI["scripts/test_chat.py"]
        Ans --> Eval["scripts/evaluate.py"]
    end

    FD -.-> SQL
    Chunks -.-> Vec
    Docs -.-> Router
```

### 数据模型（核心四表）

| 表 | 作用 |
|----|------|
| `companies` | 公司主数据（如 600519 贵州茅台） |
| `documents` | 公告主表（`status` / `original_doc_id` 支持更正链路） |
| `financial_data` | 结构化财务指标 |
| `document_chunks` | 文本切片 + `vector(1024)` |

---

## 快速启动

### 0. 环境要求

- Python 3.10+
- Docker Desktop（PostgreSQL + pgvector、Redis）
- 阿里云百炼（DashScope）API Key

### 1. 克隆并安装依赖

```bash
git clone <your-repo-url> Securities_RAG_System
cd Securities_RAG_System

python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. 配置 `.env`

在项目根目录创建 `.env`（已在 `.gitignore` 中忽略，请勿提交密钥）：

```env
DATABASE_URL=postgresql+psycopg2://securities:securities_pass@localhost:5432/securities_rag

DASHSCOPE_API_KEY=sk-你的百炼密钥

EMBEDDING_MODEL=qwen3.7-text-embedding-flash
EMBEDDING_DIM=1024
LLM_MODEL=qwen-plus
RAG_TOP_K=3
```

### 3. 启动基础设施并建表

```bash
docker compose up -d
python scripts/init_db.py
```

如需把向量列维度改为 1024（千问 flash 默认维度）：

```bash
python scripts/alter_db_dim.py
```

### 4. 放入公告 PDF 并解析入库

将 PDF 放到 `data/raw_pdfs/`，然后执行：

```bash
python scripts/run_parser.py
```

清空后重跑（可选）：

```bash
python scripts/clear_db.py
python scripts/run_parser.py
```

### 5. 启动 Web 界面

```bash
streamlit run app_web.py
```

浏览器打开提示的地址（默认 `http://localhost:8501`）。

**登录页**：默认演示账号

| 账号 | 密码 | 角色 |
|---|---|---|
| `admin` | `admin123` | 管理员（可进管理端） |
| `analyst` | `analyst123` | 普通用户（无管理端） |

可在 `.env` / Streamlit Secrets 用 `APP_USERS=user:pass:显示名:角色,...` 覆盖（角色=`admin`/`user`）。

登录后菜单：

1. **核心端-投研阅读器** — 完整问答 + 来源 + 切片  
2. **盘后速查** — 极简搜索框  
3. **桌面速查（系统悬浮窗）** — 侧边栏「打开桌面悬浮窗」会弹出**可拖到桌面任意位置**的独立窗口；本地也可用 `python scripts/desktop_widget.py` 打开置顶 OS 窗
4. **管理端** — 仅管理员可见：入库统计 + 更正链管理

### 6. 命令行联调（可选）

```bash
python scripts/test_chat.py
```

示例问题：

- `茅台最新净利润是多少？`
- `茅台2026年第三季度资产总计是多少？`
- `茅台在火星设立了几家分公司？`（应拒答）

### 7. Streamlit Cloud + Supabase

1. 在 Supabase 新建项目（若旧项目 DNS 失效 / 报 `tenant/user ... not found`，必须换新项目）。
2. SQL Editor 执行：`CREATE EXTENSION IF NOT EXISTS vector;`
3. Database → Connection string → **URI**（Direct，端口 **5432**，用户名 **postgres**）复制出来。
4. 本地 `.env` 与 Streamlit → Settings → **Secrets** 写入（模板见 `.streamlit/secrets.toml.example`）：

```toml
DATABASE_URL = "postgresql+psycopg2://postgres:密码@db.<project-ref>.supabase.co:5432/postgres"
DASHSCOPE_API_KEY = "sk-你的百炼密钥"
EMBEDDING_MODEL = "qwen3.7-text-embedding-flash"
EMBEDDING_DIM = "1024"
LLM_MODEL = "qwen-plus"
RAG_TOP_K = "3"
```

5. 本地对云库建表并入库：`python scripts/init_db.py` → `python scripts/run_parser.py`
6. Streamlit Cloud 部署 `app_web.py`，Secrets 里补上 `APP_USERS`（含 `:admin` / `:user` 角色）后点 **Redeploy**。侧边栏：核心端 / 盘后速查 /「桌面速查（小窗）」按钮；管理端仅管理员可见。

**不要用**错误的 pooler 串（常见坑：区域主机与项目不符、或项目已删导致 `ENOTFOUND tenant/user`）。

---

## 目录结构

```text
Securities_RAG_System/
├── app/
│   ├── core/
│   │   ├── config.py          # 配置（.env）
│   │   ├── db.py              # SQLAlchemy Session
│   │   └── qa_engine.py       # RAG 引擎（路由 / 检索 / 生成）
│   ├── models/
│   │   └── database.py        # ORM 四表
│   └── services/
│       └── parser.py          # PDF 解析入库
├── data/
│   ├── raw_pdfs/              # 原始公告 PDF
│   └── evaluation/            # 测试集与评估报告
├── scripts/
│   ├── init_db.py
│   ├── clear_db.py
│   ├── run_parser.py
│   ├── test_chat.py
│   ├── evaluate.py
│   └── alter_db_dim.py
├── app_web.py                 # Streamlit 前端
├── docker-compose.yml         # Postgres(pgvector) + Redis
├── requirements.txt
└── README.md
```

---

## 设计原则（简版）

1. **数字走表，叙事走向量** —— 财务绝对额不交给“运气好的 Top-K”。
2. **时间先路由，再检索** —— 「最新」不是余弦相似度能单独解决的问题。
3. **可引用才可回答** —— 每个关键结论应能落到公告名 + 页码；否则拒答。
4. **用评估护航迭代** —— 任何 Prompt / 检索改动都用同一套 20 题回归。

---

## License

本项目用于学习与研究演示。使用前请遵守公告版权与数据使用规范，勿将 API Key 提交到公开仓库。
