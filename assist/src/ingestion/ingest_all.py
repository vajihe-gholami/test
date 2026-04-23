"""Ingest all data files from assist/data/ into the ChromaDB vector store."""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path

from database.paths import default_chroma_persist_path
from database.vector_store import CompanyKnowledgeVectorStore, reset_persistent_chroma
from ingestion.clean_load import (
    append_chunks_to_store,
    crm_rows_to_chunks,
    unstructured_text_to_chunks,
)

logger = logging.getLogger(__name__)

_ASSIST_ROOT = Path(__file__).resolve().parents[2]
_DATA_DIR = _ASSIST_ROOT / "data"


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _read_json(path: Path) -> list | dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _ingest_crm_csvs(store: CompanyKnowledgeVectorStore) -> int:
    """Ingest CRM CSV files as structured rows."""
    total = 0
    crm_dir = _DATA_DIR / "crm_records"
    if not crm_dir.exists():
        return 0
    for csv_file in sorted(crm_dir.glob("*.csv")):
        rows = _read_csv_rows(csv_file)
        chunks = crm_rows_to_chunks(rows, file_path=str(csv_file))
        ids = append_chunks_to_store(store, chunks)
        logger.info("Ingested %d CRM rows from %s", len(ids), csv_file.name)
        total += len(ids)
    return total


def _ingest_text_files(store: CompanyKnowledgeVectorStore) -> int:
    """Ingest all .txt files under data/documets/ and data/files/."""
    total = 0
    for subdir in ["documets", "files"]:
        base = _DATA_DIR / subdir
        if not base.exists():
            continue
        for txt_file in sorted(base.rglob("*.txt")):
            text = _read_text(txt_file)
            source_type = "doc"
            if "faq" in txt_file.parts:
                source_type = "faq"
            elif "policies" in txt_file.parts:
                source_type = "policy"
            elif "proposals" in txt_file.parts:
                source_type = "proposal"
            elif "services" in txt_file.parts:
                source_type = "service"
            chunks = unstructured_text_to_chunks(
                text, file_path=str(txt_file), source_type=source_type,
            )
            ids = append_chunks_to_store(store, chunks)
            logger.info("Ingested %d chunks from %s", len(ids), txt_file.name)
            total += len(ids)
    return total


def _ingest_emails(store: CompanyKnowledgeVectorStore) -> int:
    """Ingest email threads from JSON."""
    total = 0
    email_file = _DATA_DIR / "emails" / "email_threads.json"
    if not email_file.exists():
        return 0
    threads = _read_json(email_file)
    for thread in threads:
        thread_id = thread.get("thread_id", "unknown")
        customer_id = thread.get("customer_id")
        subject = thread.get("subject", "")
        messages = thread.get("messages", [])
        body_parts = [f"Subject: {subject}"]
        for msg in messages:
            body_parts.append(
                f"From: {msg.get('from_name', '')} ({msg.get('timestamp', '')})\n"
                f"{msg.get('body', '')}"
            )
        full_text = "\n\n".join(body_parts)
        chunks = unstructured_text_to_chunks(
            full_text,
            file_path=str(email_file) + f"#{thread_id}",
            source_type="email",
            customer_id=customer_id,
        )
        ids = append_chunks_to_store(store, chunks)
        total += len(ids)
    logger.info("Ingested %d email chunks from %s", total, email_file.name)
    return total


def _ingest_tickets(store: CompanyKnowledgeVectorStore) -> int:
    """Ingest support tickets CSV as CRM-style rows."""
    total = 0
    ticket_file = _DATA_DIR / "tickets" / "support_tickets_80.csv"
    if not ticket_file.exists():
        return 0
    rows = _read_csv_rows(ticket_file)
    chunks = crm_rows_to_chunks(rows, file_path=str(ticket_file))
    ids = append_chunks_to_store(store, chunks)
    logger.info("Ingested %d ticket rows from %s", len(ids), ticket_file.name)
    return len(ids)


def _ingest_sales(store: CompanyKnowledgeVectorStore) -> int:
    """Ingest sales notes and meeting notes."""
    total = 0
    # Sales notes CSV
    sales_csv = _DATA_DIR / "sales" / "sales_notes.csv"
    if sales_csv.exists():
        rows = _read_csv_rows(sales_csv)
        chunks = crm_rows_to_chunks(rows, file_path=str(sales_csv))
        ids = append_chunks_to_store(store, chunks)
        logger.info("Ingested %d sales rows from %s", len(ids), sales_csv.name)
        total += len(ids)

    # Meeting notes (text files)
    meetings_dir = _DATA_DIR / "sales" / "meeting_notes_15_files" / "meeting_notes"
    if meetings_dir.exists():
        for txt_file in sorted(meetings_dir.glob("*.txt")):
            text = _read_text(txt_file)
            chunks = unstructured_text_to_chunks(
                text, file_path=str(txt_file), source_type="meeting_note",
            )
            ids = append_chunks_to_store(store, chunks)
            total += len(ids)
        logger.info("Ingested meeting notes: %d chunks total", total)
    return total


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s",
    )

    persist = default_chroma_persist_path()
    logger.info("Resetting ChromaDB at %s ...", persist)
    reset_persistent_chroma(persist_path=persist, wipe_files=True)

    logger.info("Initializing vector store (Ollama embeddings) ...")
    store = CompanyKnowledgeVectorStore(persist_path=str(persist))

    total = 0
    total += _ingest_crm_csvs(store)
    total += _ingest_text_files(store)
    total += _ingest_emails(store)
    total += _ingest_tickets(store)
    total += _ingest_sales(store)

    logger.info("=== Ingestion complete: %d total chunks ===", total)
    logger.info("Collection count: %d", store.collection.count())


if __name__ == "__main__":
    main()
