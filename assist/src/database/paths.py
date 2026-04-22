"""Filesystem paths for disk-backed Chroma (local RAG)."""

from __future__ import annotations

import os
from pathlib import Path

CHROMA_PERSIST_ENV = "CHROMA_PERSIST_DIR"


def assist_project_root() -> Path:
    """Return the ``assist`` package root (directory containing ``pyproject.toml``)."""
    return Path(__file__).resolve().parents[2]


def default_chroma_persist_path() -> Path:
    """Default Chroma persist directory under ``assist/data/processed/chroma``.

    Override with the environment variable :envvar:`CHROMA_PERSIST_DIR` (absolute
    or relative path).

    Returns:
        Resolved directory where ``chromadb.PersistentClient`` stores SQLite
        and segment files.
    """
    override = os.environ.get(CHROMA_PERSIST_ENV)
    if override:
        return Path(override).expanduser().resolve()
    return (assist_project_root() / "data" / "processed" / "chroma").resolve()
