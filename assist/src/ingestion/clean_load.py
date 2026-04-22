"""Token-based chunking and CRM row normalization for Chroma ingest."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any

from llama_index.core.node_parser import TokenTextSplitter
from llama_index.core.schema import Document

from database.schema import CompanyKnowledgeMetadata
from database.vector_store import CompanyKnowledgeVectorStore

CHUNK_TOKENS = 400
CHUNK_OVERLAP_RATIO = 0.1


def stable_chunk_id(source_path: str, chunk_index: int) -> str:
    """Return a deterministic id for a chunk within a source file.

    Args:
        source_path: Logical source key (file path or ``path#rowN`` for CRM).
        chunk_index: Zero-based chunk index inside that source.

    Returns:
        Hex digest used as Chroma / LlamaIndex node id for idempotent re-ingest.
    """
    raw = f"{source_path}\n{chunk_index}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _token_splitter() -> TokenTextSplitter:
    overlap = max(0, int(CHUNK_TOKENS * CHUNK_OVERLAP_RATIO))
    return TokenTextSplitter(chunk_size=CHUNK_TOKENS, chunk_overlap=overlap)


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise TypeError("Expected string-like CRM field, got boolean.")
    s = str(value).strip()
    return s or None


def format_crm_row_as_text(row: Mapping[str, Any]) -> str:
    """Flatten a CRM / tabular record into one embeddable line."""
    parts = [
        f"{k}={v}"
        for k, v in sorted(row.items(), key=lambda kv: kv[0])
        if v is not None and str(v).strip() != ""
    ]
    return " ".join(parts)


def unstructured_text_to_chunks(
    text: str,
    *,
    file_path: str,
    source_type: str = "doc",
    customer_id: str | None = None,
    record_type: str | None = None,
    status: str | None = None,
) -> list[tuple[str, CompanyKnowledgeMetadata, str]]:
    """Split unstructured text into token-bounded chunks with metadata and ids.

    Args:
        text: Raw document body.
        file_path: Path under ``data/raw`` (or logical id) for citations.
        source_type: High-level category (``doc``, ``email``, etc.).
        customer_id: Optional CRM id when the document ties to an account.
        record_type: Optional CRM record type.
        status: Optional status string.

    Returns:
        Tuples of ``(chunk_text, metadata, stable_chunk_id)`` ready for
        :meth:`database.vector_store.CompanyKnowledgeVectorStore.add_documents`.
    """
    if not text.strip():
        return []
    splitter = _token_splitter()
    doc = Document(text=text, metadata={})
    nodes = splitter.get_nodes_from_documents([doc])
    out: list[tuple[str, CompanyKnowledgeMetadata, str]] = []
    for i, node in enumerate(nodes):
        meta = CompanyKnowledgeMetadata(
            source_type=source_type,
            customer_id=customer_id,
            record_type=record_type,
            status=status,
            file_path=file_path,
        )
        cid = stable_chunk_id(file_path, i)
        out.append((node.get_content(), meta, cid))
    return out


def crm_rows_to_chunks(
    rows: Sequence[Mapping[str, Any]],
    *,
    file_path: str,
) -> list[tuple[str, CompanyKnowledgeMetadata, str]]:
    """Treat each CRM row as one discrete document (per project overview).

    Args:
        rows: Table rows as mappings; ``customer_id``, ``record_type``, and
            ``status`` are picked up when present.
        file_path: Source file path for citations.

    Returns:
        Tuples of ``(row_text, metadata, stable_chunk_id)``.
    """
    out: list[tuple[str, CompanyKnowledgeMetadata, str]] = []
    for i, row in enumerate(rows):
        text = format_crm_row_as_text(row)
        if not text.strip():
            continue
        meta = CompanyKnowledgeMetadata(
            source_type="crm",
            customer_id=_optional_str(row.get("customer_id")),
            record_type=_optional_str(row.get("record_type")),
            status=_optional_str(row.get("status")),
            file_path=file_path,
        )
        row_key = f"{file_path}#row{i}"
        cid = stable_chunk_id(row_key, 0)
        out.append((text, meta, cid))
    return out


def append_chunks_to_store(
    store: CompanyKnowledgeVectorStore,
    chunks: Sequence[tuple[str, CompanyKnowledgeMetadata, str]],
    *,
    batch_size: int | None = None,
) -> list[str]:
    """Embed and persist prepared chunks using stable ids.

    Args:
        store: Initialized vector store (Ollama + Chroma).
        chunks: Output from :func:`unstructured_text_to_chunks` or
            :func:`crm_rows_to_chunks`.
        batch_size: Optional ingest batch size override.

    Returns:
        Node ids written to Chroma, in order.
    """
    pairs = [(text, meta) for text, meta, _ in chunks]
    ids = [cid for _, _, cid in chunks]
    return store.add_documents(pairs, chunk_ids=ids, batch_size=batch_size)
