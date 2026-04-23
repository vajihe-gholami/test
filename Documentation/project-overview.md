# Project overview

This document describes the **local hybrid RAG** workspace as it is implemented today. Application code lives under **`assist/`**; high-level notes and phases also live under **`Documentation/`**. Cursor rules in **`.cursor/rules/`** capture stack conventions (Ollama, LlamaIndex, Pydantic, FastAPI, Streamlit, grounded RAG prompts, try-except-log handling for ingestion, asyncio for blocking inference calls, and CPU- and RAM-oriented defaults).

## Repository layout (simplified)

```text
.
├── Documentation/           # This file, implementation phases, loader notes
├── assist/                  # Poetry project: RAG database, ingestion, API, CrewAI
│   ├── pyproject.toml
│   ├── agentstack.json      # CrewAI / AgentStack marker
│   ├── data/                # Sample CRM, tickets, emails, sales, docs (see below)
│   │   ├── processed/chroma/   # Default Chroma persist dir (created at runtime)
│   │   ├── crm_records/
│   │   ├── tickets/
│   │   ├── emails/
│   │   ├── sales/
│   │   ├── documets/        # Typo preserved: FAQ, policies, services, etc.
│   │   └── files/           # Proposal and feature .txt bundles
│   └── src/
│       ├── main.py          # CrewAI entry (`crewai run` / `python src/main.py`)
│       ├── server.py        # FastAPI RAG API + static UI
│       ├── crew.py          # Crew wiring
│       ├── config/          # agents.yaml, tasks.yaml
│       ├── database/        # Chroma + LlamaIndex vector store, schema, constants
│       ├── ingestion/       # ingest_all, clean_load (chunking + CRM flattening)
│       └── tools/           # RAGSearchTool for agents
├── .cursor/rules/           # project-layout.mdc, cursor-rules.mdc
└── scripts/                 # Utility scripts (may be empty)
```

Optional **`CHROMA_PERSIST_DIR`** can override the default persist path (see `assist/src/database/paths.py`).

## Vision

A **privacy-first**, mostly **local** retrieval-augmented generation setup that combines **structured** CRM-style rows with **unstructured** text (policies, FAQs, emails, meeting notes). Answers are expected to stay **grounded** in retrieved chunks: the FastAPI layer uses an explicit system prompt and similarity thresholds; insufficient evidence yields a fixed refusal message.

The codebase still includes **batching and small embed batches** in the vector store to keep peak memory reasonable on modest machines, even though the configured chat model name is large (see below).

## AI stack (as wired in code)

| Concern | Implementation |
|--------|------------------|
| **Embeddings** | **Ollama** at `http://localhost:11434`, model **`nomic-embed-text`**, via LlamaIndex `OllamaEmbedding` (`assist/src/database/vector_store.py`). |
| **Chat LLM (FastAPI `/api/ask`)** | **Ollama** `Client.chat`, model **`qwen3-coder:30b`**, same host (`assist/src/server.py`). Change `OLLAMA_MODEL` there if you need a smaller local model. |
| **Vector database** | **ChromaDB** persistent client; collection **`company_knowledge`**; embeddings are supplied by LlamaIndex (Chroma **`embedding_function=None`** so Chroma does not load its own default embedder). |
| **Orchestration / indexing** | **LlamaIndex** (`VectorStoreIndex`, `ChromaVectorStore`, `TokenTextSplitter`). |
| **Agents (optional)** | **CrewAI** (`assist/src/main.py`, `crew.py`, YAML configs). Agent LLM provider is **not** hard-coded to Ollama in YAML; typical CrewAI env keys may apply—see `.env.example`. The **`RAGSearchTool`** reads the same Chroma store as the API. |

Dependencies are declared in **`assist/pyproject.toml`** (Poetry). The RAG database path intentionally avoids cloud OpenAI embeddings in that package’s own code paths.

## Chunking and metadata

- **Unstructured text** (docs, emails, meeting notes): **LlamaIndex `TokenTextSplitter`** with **400 tokens** per chunk and **10% overlap** (`assist/src/ingestion/clean_load.py`).
- **Tabular rows** (CRM CSVs, tickets, sales notes): each row is flattened to a single **`key=value`** line (`format_crm_row_as_text`) and stored with stable ids.
- **Metadata** is validated with Pydantic (`CompanyKnowledgeMetadata`): fields such as `source_type`, `file_path`, optional `customer_id`, `record_type`, `status` (`assist/src/database/schema.py`).

## Ingestion

- **CLI**: `poetry run ingest-all` (script in `pyproject.toml`) runs `ingestion.ingest_all:main`, which resets Chroma at the persist path and loads:
  - `data/crm_records/*.csv`
  - `data/documets/**` and `data/files/**/*.txt` (with `source_type` inferred from path segments)
  - `data/emails/email_threads.json`
  - `data/tickets/support_tickets_80.csv`
  - `data/sales/sales_notes.csv` and meeting note `.txt` files under `data/sales/meeting_notes_15_files/meeting_notes/`
- **API**: `POST /api/reindex` on the FastAPI app performs the same ingestion sequence after wiping the collection (see `assist/src/server.py`).

## Retrieval and groundedness

- **Hybrid search** (`CompanyKnowledgeVectorStore.hybrid_search`): **semantic** retrieval first; if fewer than `top_k` hits, **keyword** search (`$contains` on document text) **backfills** remaining slots. Duplicates are merged.
- **Minimum similarity**: default floor **`0.4`** (`DEFAULT_MIN_SIMILARITY` in `assist/src/database/constants.py`). Below-threshold vector hits are dropped in `retrieve`; empty retrieval yields **`INSUFFICIENT_EVIDENCE_MESSAGE`** (same constants module).
- **Defaults**: the vector store’s internal default `top_k` is **3** when callers pass `None`; the **HTTP API** defaults **`top_k` to 5** on `/api/query` and `/api/ask`. The **CrewAI `RAGSearchTool`** calls semantic **`retrieve`** with **`top_k=5`** (not the hybrid merger).

## FastAPI surface

Run from `assist/` (see `server.py` docstring), e.g. `poetry run python src/server.py`.

| Endpoint | Role |
|----------|------|
| `GET /` | Serves `src/templates/index.html` |
| `GET /api/status` | Chunk count, indexing flag, persist path |
| `POST /api/query` | Hybrid search only; returns hits and optional insufficient-evidence message |
| `POST /api/ask` | Hybrid search + Ollama chat with grounded system prompt; returns answer and `sources` |
| `POST /api/reindex` | Full wipe + re-ingest |

The `/api/ask` system prompt requires answers **only from provided context**, refusal wording if context is insufficient, and **citations** to sources in the context block.

## CrewAI path

`assist/src/main.py` kicks off **`AssistCrew`** with topic inputs; agents are defined in **`config/agents.yaml`** and tasks in **`config/tasks.yaml`**. The researcher agent uses **`RAGSearchTool`**, which queries the same Chroma-backed index as the REST API.

## Related docs

- **`Documentation/implemantation-phases.md`** — phased delivery notes (filename spelling preserved).
- **`.cursor/rules/project-layout.mdc`** — path map and data folder listing.
- **`.cursor/rules/cursor-rules.mdc`** — stack and coding conventions (e.g. Ollama-only for app LLM calls in those rules; align `OLLAMA_MODEL` in `server.py` with your hardware).
