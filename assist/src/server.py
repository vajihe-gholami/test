"""FastAPI web server for the assist RAG system.

Run with:  poetry run python src/server.py
Opens at:  http://localhost:8000
"""

from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

import ollama as ollama_client
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from database.constants import DEFAULT_MIN_SIMILARITY, INSUFFICIENT_EVIDENCE_MESSAGE
from database.paths import default_chroma_persist_path
from database.vector_store import CompanyKnowledgeVectorStore, reset_persistent_chroma
from ingestion.ingest_all import (
    _ingest_crm_csvs,
    _ingest_emails,
    _ingest_sales,
    _ingest_text_files,
    _ingest_tickets,
)

OLLAMA_MODEL = "qwen3-coder:30b"
OLLAMA_BASE_URL = "http://localhost:11434"

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

_store: CompanyKnowledgeVectorStore | None = None
_indexing = False

_TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"


def _get_store() -> CompanyKnowledgeVectorStore:
    global _store
    if _store is None:
        _store = CompanyKnowledgeVectorStore(
            persist_path=str(default_chroma_persist_path()),
        )
    return _store


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting up — loading vector store ...")
    _get_store()
    logger.info("Vector store ready. Collection has %d chunks.", _get_store().collection.count())
    yield
    logger.info("Shutting down.")


app = FastAPI(title="Assist RAG", lifespan=lifespan)


# ── Models ──────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)
    source_type: str | None = Field(default=None)
    min_similarity: float = Field(default=DEFAULT_MIN_SIMILARITY, ge=0.0, le=1.0)


class HitResult(BaseModel):
    rank: int
    score: float
    source_type: str
    file_path: str
    customer_id: str | None = None
    text: str


class QueryResponse(BaseModel):
    query: str
    total_hits: int
    elapsed_ms: int
    results: list[HitResult]
    message: str | None = None


class IndexStatus(BaseModel):
    chunk_count: int
    is_indexing: bool
    persist_path: str


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)
    source_type: str | None = Field(default=None)
    min_similarity: float = Field(default=DEFAULT_MIN_SIMILARITY, ge=0.0, le=1.0)


class AskResponse(BaseModel):
    query: str
    answer: str
    sources: list[HitResult]
    elapsed_ms: int


class ReindexResponse(BaseModel):
    status: str
    chunks_before: int
    chunks_after: int
    elapsed_s: float


# ── API endpoints ───────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def index_page():
    html = (_TEMPLATES_DIR / "index.html").read_text(encoding="utf-8")
    return HTMLResponse(content=html)


@app.get("/api/status", response_model=IndexStatus)
async def status():
    store = _get_store()
    return IndexStatus(
        chunk_count=store.collection.count(),
        is_indexing=_indexing,
        persist_path=str(default_chroma_persist_path()),
    )


@app.post("/api/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    store = _get_store()
    t0 = time.perf_counter()

    metadata_where = None
    if req.source_type:
        metadata_where = {"source_type": req.source_type}

    hits = await asyncio.to_thread(
        store.hybrid_search,
        req.query,
        top_k=req.top_k,
        metadata_where=metadata_where,
        min_similarity=req.min_similarity,
    )

    elapsed_ms = int((time.perf_counter() - t0) * 1000)

    results = []
    for i, hit in enumerate(hits, start=1):
        score = float(hit.score or 0.0)
        meta = hit.node.metadata
        results.append(HitResult(
            rank=i,
            score=round(score, 4),
            source_type=meta.get("source_type", "unknown"),
            file_path=meta.get("file_path", "unknown"),
            customer_id=meta.get("customer_id"),
            text=hit.node.get_content()[:600],
        ))

    message = None
    if not results:
        message = INSUFFICIENT_EVIDENCE_MESSAGE

    return QueryResponse(
        query=req.query,
        total_hits=len(results),
        elapsed_ms=elapsed_ms,
        results=results,
        message=message,
    )


_SYSTEM_PROMPT = """\
You are a company knowledge assistant. You MUST follow these rules strictly:

1. ONLY answer questions using the CONTEXT provided below.
2. If the CONTEXT does not contain enough information to answer the question, \
say exactly: "I cannot answer this question based on the available data."
3. NEVER use your own knowledge, training data, or make assumptions beyond the CONTEXT.
4. NEVER invent, guess, or hallucinate information that is not explicitly present in the CONTEXT.
5. Always cite which source(s) you used from the CONTEXT in your answer.
6. Keep your answer concise and factual.
"""


def _build_context_block(hits: list) -> str:
    """Format retrieved hits into a numbered context block for the LLM."""
    parts: list[str] = []
    for i, hit in enumerate(hits, start=1):
        meta = hit.node.metadata
        source = meta.get("file_path", "unknown")
        stype = meta.get("source_type", "unknown")
        cid = meta.get("customer_id", "")
        text = hit.node.get_content()[:800]
        parts.append(
            f"[Source {i}] type={stype} file={source}"
            + (f" customer={cid}" if cid else "")
            + f"\n{text}"
        )
    return "\n\n---\n\n".join(parts)


@app.post("/api/ask", response_model=AskResponse)
async def ask(req: AskRequest):
    store = _get_store()
    t0 = time.perf_counter()

    metadata_where = None
    if req.source_type:
        metadata_where = {"source_type": req.source_type}

    hits = await asyncio.to_thread(
        store.hybrid_search,
        req.query,
        top_k=req.top_k,
        metadata_where=metadata_where,
        min_similarity=req.min_similarity,
    )

    sources = []
    for i, hit in enumerate(hits, start=1):
        score = float(hit.score or 0.0)
        meta = hit.node.metadata
        sources.append(HitResult(
            rank=i,
            score=round(score, 4),
            source_type=meta.get("source_type", "unknown"),
            file_path=meta.get("file_path", "unknown"),
            customer_id=meta.get("customer_id"),
            text=hit.node.get_content()[:600],
        ))

    if not hits:
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return AskResponse(
            query=req.query,
            answer=INSUFFICIENT_EVIDENCE_MESSAGE,
            sources=[],
            elapsed_ms=elapsed_ms,
        )

    context_block = _build_context_block(hits)
    user_message = (
        f"CONTEXT:\n{context_block}\n\n---\n\n"
        f"QUESTION: {req.query}"
    )

    def _call_llm() -> str:
        client = ollama_client.Client(host=OLLAMA_BASE_URL)
        resp = client.chat(
            model=OLLAMA_MODEL,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
        )
        return resp.message.content

    answer = await asyncio.to_thread(_call_llm)
    elapsed_ms = int((time.perf_counter() - t0) * 1000)

    return AskResponse(
        query=req.query,
        answer=answer,
        sources=sources,
        elapsed_ms=elapsed_ms,
    )


@app.post("/api/reindex", response_model=ReindexResponse)
async def reindex():
    global _store, _indexing

    if _indexing:
        return JSONResponse(
            status_code=409,
            content={"detail": "Re-indexing is already in progress."},
        )

    _indexing = True
    try:
        chunks_before = _get_store().collection.count()
        t0 = time.perf_counter()

        persist = default_chroma_persist_path()

        def _do_reindex() -> int:
            global _store
            reset_persistent_chroma(persist_path=persist, wipe_files=True)
            _store = CompanyKnowledgeVectorStore(persist_path=str(persist))
            total = 0
            total += _ingest_crm_csvs(_store)
            total += _ingest_text_files(_store)
            total += _ingest_emails(_store)
            total += _ingest_tickets(_store)
            total += _ingest_sales(_store)
            return total

        total = await asyncio.to_thread(_do_reindex)
        elapsed = time.perf_counter() - t0

        return ReindexResponse(
            status="completed",
            chunks_before=chunks_before,
            chunks_after=total,
            elapsed_s=round(elapsed, 2),
        )
    finally:
        _indexing = False


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
