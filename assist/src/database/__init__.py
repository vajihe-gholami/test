"""Persistent Chroma + LlamaIndex vector layer for local hybrid RAG."""

from .constants import DEFAULT_MIN_SIMILARITY, INSUFFICIENT_EVIDENCE_MESSAGE
from .paths import CHROMA_PERSIST_ENV, assist_project_root, default_chroma_persist_path
from .schema import CompanyKnowledgeMetadata
from .vector_store import (
    CompanyKnowledgeVectorStore,
    reset_persistent_chroma,
    retrieval_sufficient,
)

__all__ = [
    "CHROMA_PERSIST_ENV",
    "CompanyKnowledgeMetadata",
    "CompanyKnowledgeVectorStore",
    "DEFAULT_MIN_SIMILARITY",
    "INSUFFICIENT_EVIDENCE_MESSAGE",
    "assist_project_root",
    "default_chroma_persist_path",
    "reset_persistent_chroma",
    "retrieval_sufficient",
]
