"""CrewAI tool that wraps the local ChromaDB vector store for RAG queries."""

from __future__ import annotations

from crewai.tools import BaseTool
from pydantic import Field

from database.constants import DEFAULT_MIN_SIMILARITY, INSUFFICIENT_EVIDENCE_MESSAGE
from database.paths import default_chroma_persist_path
from database.vector_store import CompanyKnowledgeVectorStore, retrieval_sufficient


_store: CompanyKnowledgeVectorStore | None = None


def _get_store() -> CompanyKnowledgeVectorStore:
    global _store
    if _store is None:
        _store = CompanyKnowledgeVectorStore(
            persist_path=str(default_chroma_persist_path()),
        )
    return _store


class RAGSearchTool(BaseTool):
    name: str = "Local Knowledge Search"
    description: str = (
        "Search the local company knowledge base (CRM records, emails, "
        "support tickets, meeting notes, FAQs, policies, proposals, and service docs). "
        "Input should be a natural language question or search query. "
        "Returns relevant document chunks with source citations."
    )

    def _run(self, query: str) -> str:
        store = _get_store()
        hits = store.retrieve(query, top_k=5)

        if not retrieval_sufficient(hits, DEFAULT_MIN_SIMILARITY):
            return INSUFFICIENT_EVIDENCE_MESSAGE

        parts: list[str] = []
        for i, hit in enumerate(hits, start=1):
            score = float(hit.score or 0.0)
            if score < DEFAULT_MIN_SIMILARITY:
                continue
            text = hit.node.get_content()[:500]
            meta = hit.node.metadata
            source = meta.get("file_path", "unknown")
            source_type = meta.get("source_type", "unknown")
            parts.append(
                f"[Result {i}] (score={score:.3f}, type={source_type})\n"
                f"Source: {source}\n"
                f"{text}\n"
            )

        return "\n---\n".join(parts) if parts else INSUFFICIENT_EVIDENCE_MESSAGE
