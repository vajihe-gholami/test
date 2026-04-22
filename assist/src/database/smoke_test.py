"""Chroma + Ollama smoke test for the ``assist`` package.

Run after ``poetry install`` from the ``assist`` directory::

    poetry run vector-store-smoke

Requires ``ollama serve`` and ``ollama pull nomic-embed-text`` for ingest and
query. Chroma heartbeat does not require Ollama.
"""

from __future__ import annotations

import logging
from pathlib import Path

from database.constants import DEFAULT_MIN_SIMILARITY, INSUFFICIENT_EVIDENCE_MESSAGE
from database.paths import default_chroma_persist_path
from database.schema import CompanyKnowledgeMetadata
from database.vector_store import CompanyKnowledgeVectorStore, retrieval_sufficient

logger = logging.getLogger(__name__)

# ``assist`` project root (parent of ``src/``)
_ASSIST_ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    """Connect to Chroma, ingest sample rows, and run one query."""
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )

    persist = default_chroma_persist_path()
    logger.info("Chroma persist path: %s", persist)

    store = CompanyKnowledgeVectorStore(
        persist_path=str(persist),
        ollama_base_url="http://localhost:11434",
    )

    hb = store.heartbeat()
    if hb is None:
        logger.error("Chroma heartbeat failed; check disk permissions and path.")
        return
    logger.info("Chroma heartbeat ok (ns since epoch): %s", hb)

    data_dir = _ASSIST_ROOT / "data" / "raw"
    samples: list[tuple[str, CompanyKnowledgeMetadata]] = [
        (
            "Acme renewed enterprise plan for $12k ARR.",
            CompanyKnowledgeMetadata(
                source_type="crm",
                customer_id="cust-1001",
                record_type="deal",
                status="won",
                file_path=str(data_dir / "crm_export.json"),
            ),
        ),
        (
            "Subject: Q3 roadmap\nWe will ship hybrid search in April.",
            CompanyKnowledgeMetadata(
                source_type="email",
                customer_id=None,
                file_path=str(data_dir / "thread_42.eml"),
            ),
        ),
    ]

    try:
        ids = store.add_documents(samples, batch_size=1)
        logger.info("Inserted %d nodes: %s", len(ids), ids[:3])
    except Exception:
        logger.exception(
            "Ingest failed (is Ollama running with nomic-embed-text available?)."
        )
        return

    try:
        hits = store.retrieve("What happened with Acme?", top_k=3)
        filtered = store.retrieve(
            "What happened with Acme?",
            top_k=3,
            metadata_where={"source_type": "crm"},
        )
    except Exception:
        logger.exception("Query failed.")
        return

    sufficient = retrieval_sufficient(hits, DEFAULT_MIN_SIMILARITY)
    logger.info(
        "Groundedness check (any hit >= %.2f): %s",
        DEFAULT_MIN_SIMILARITY,
        sufficient,
    )
    if not sufficient:
        logger.info("Guard message: %s", INSUFFICIENT_EVIDENCE_MESSAGE)

    logger.info("Filtered (source_type=crm) hit count: %d", len(filtered))

    for i, hit in enumerate(hits, start=1):
        text = hit.node.get_content()[:200].replace("\n", " ")
        logger.info(
            "Hit %d score=%.4f meta=%s text=%r",
            i,
            float(hit.score or 0.0),
            hit.node.metadata,
            text,
        )


if __name__ == "__main__":
    main()
