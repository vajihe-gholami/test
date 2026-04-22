"""ChromaDB + LlamaIndex vector store for disk-backed hybrid RAG (8GB-class hosts)."""

from __future__ import annotations

import logging
import re
import shutil
from collections.abc import Sequence
from pathlib import Path
from uuid import uuid4

import chromadb
from chromadb.api.models.Collection import Collection
from llama_index.core import VectorStoreIndex
from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.core.vector_stores.types import MetadataFilter, MetadataFilters
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

from .paths import default_chroma_persist_path
from .schema import CompanyKnowledgeMetadata

logger = logging.getLogger(__name__)

DEFAULT_COLLECTION = "company_knowledge"
DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_EMBED_MODEL = "nomic-embed-text"
DEFAULT_TOP_K = 3
# Smaller batches reduce peak RSS on 8GB machines during embed + add.
DEFAULT_INGESTION_BATCH_SIZE = 16
DEFAULT_EMBED_BATCH_SIZE = 8


def reset_persistent_chroma(
    persist_path: str | Path | None = None,
    collection_name: str = DEFAULT_COLLECTION,
    *,
    wipe_files: bool = False,
) -> None:
    """Remove the Chroma collection or wipe the on-disk store after schema changes.

    If embeddings dimension or metadata layout is incompatible with an existing
    index, call this before re-ingesting. By default the named collection is
    deleted while leaving other collections intact. Set ``wipe_files=True`` to
    remove the entire persist directory (stronger reset).

    Args:
        persist_path: Path passed to :class:`chromadb.PersistentClient`. When
            omitted, uses :func:`default_chroma_persist_path`.
        collection_name: Collection to drop when ``wipe_files`` is false.
        wipe_files: When true, delete the persist directory tree after the client
            releases file handles.

    Raises:
        OSError: If the directory cannot be removed when ``wipe_files`` is true.
    """
    path = Path(persist_path).expanduser().resolve() if persist_path else default_chroma_persist_path()
    if wipe_files:
        if path.exists():
            shutil.rmtree(path)
            logger.info("Removed Chroma persist directory at %s", path)
        return

    client = chromadb.PersistentClient(path=str(path))
    try:
        client.delete_collection(name=collection_name)
        logger.info("Deleted Chroma collection %r at %s", collection_name, path)
    except Exception:
        logger.exception(
            "Could not delete collection %r (it may not exist).",
            collection_name,
        )


def retrieval_sufficient(
    hits: Sequence[NodeWithScore],
    min_similarity: float,
) -> bool:
    """Return True if at least one hit meets the similarity floor.

    Scores come from LlamaIndex + Chroma (``exp(-L2_distance)``), so higher is
    better and values typically fall in ``(0, 1]``.

    Args:
        hits: Retrieved nodes with optional scores.
        min_similarity: Minimum acceptable score (e.g. ``0.4`` from project overview).

    Returns:
        Whether any hit is scored at or above ``min_similarity``.
    """
    return any(
        h.score is not None and float(h.score) >= min_similarity for h in hits
    )


class CompanyKnowledgeVectorStore:
    """Disk-persistent Chroma collection with Ollama embeddings and batched ingest.

    Uses :class:`chromadb.PersistentClient` so vectors survive process restarts.
    Embeddings are produced by Ollama (``nomic-embed-text``) and written through
    LlamaIndex's :class:`~llama_index.vector_stores.chroma.ChromaVectorStore`,
    keeping memory bounded via small batch sizes suitable for ~8GB RAM hosts
    (see project hardware notes).

    Attributes:
        client: Underlying Chroma persistent client.
        collection: Chroma ``Collection`` for ``company_knowledge``.
        embed_model: LlamaIndex Ollama embedding adapter.
        vector_store: Chroma-backed vector store.
        index: Vector index used for retrieval and ingestion.
    """

    def __init__(
        self,
        persist_path: str | Path | None = None,
        collection_name: str = DEFAULT_COLLECTION,
        ollama_base_url: str = DEFAULT_OLLAMA_URL,
        embedding_model: str = DEFAULT_EMBED_MODEL,
        default_top_k: int = DEFAULT_TOP_K,
        ingestion_batch_size: int = DEFAULT_INGESTION_BATCH_SIZE,
        embed_batch_size: int = DEFAULT_EMBED_BATCH_SIZE,
    ) -> None:
        self._persist_path = (
            Path(persist_path).expanduser().resolve()
            if persist_path is not None
            else default_chroma_persist_path()
        )
        self._collection_name = collection_name
        self._default_top_k = default_top_k
        self._ingestion_batch_size = ingestion_batch_size

        self.client = self._init_client()
        self.collection = self._init_collection()
        self.embed_model = OllamaEmbedding(
            model_name=embedding_model,
            base_url=ollama_base_url,
            embed_batch_size=embed_batch_size,
        )
        self.vector_store = ChromaVectorStore(chroma_collection=self.collection)
        # StorageContext is built inside ``from_vector_store``; embeddings are
        # supplied by ``embed_model`` (Ollama ``nomic-embed-text``).
        self.index = VectorStoreIndex.from_vector_store(
            self.vector_store,
            embed_model=self.embed_model,
        )

    def _init_client(self) -> chromadb.PersistentClient:
        """Create a persistent Chroma client, logging and re-raising on failure."""
        self._persist_path.mkdir(parents=True, exist_ok=True)
        try:
            client = chromadb.PersistentClient(path=str(self._persist_path))
        except Exception:
            logger.exception(
                "Failed to initialize PersistentClient at %s",
                self._persist_path,
            )
            raise
        return client

    def _init_collection(self) -> Collection:
        """Return the ``company_knowledge`` collection, logging on failure."""
        try:
            # Embeddings are always provided by LlamaIndex + Ollama; avoid loading
            # Chroma's default embedding model into RAM on constrained laptops.
            return self.client.get_or_create_collection(
                name=self._collection_name,
                embedding_function=None,
            )
        except Exception:
            logger.exception(
                "Failed to get_or_create collection %r under %s",
                self._collection_name,
                self._persist_path,
            )
            raise

    def heartbeat(self) -> int | None:
        """Return Chroma's nanosecond heartbeat timestamp, or ``None`` on error."""
        try:
            return int(self.client.heartbeat())
        except Exception:
            logger.exception("Chroma heartbeat failed.")
            return None

    def add_documents(
        self,
        documents: Sequence[tuple[str, CompanyKnowledgeMetadata]],
        *,
        chunk_ids: Sequence[str] | None = None,
        batch_size: int | None = None,
    ) -> list[str]:
        """Embed and upsert documents in bounded batches.

        Args:
            documents: Pairs of chunk text and validated metadata.
            chunk_ids: Optional stable ids (same length as ``documents``). When
                omitted, random UUIDs are generated per chunk.
            batch_size: Override for the default ingestion batch size.

        Returns:
            Node ids for inserted chunks, in order.

        Raises:
            ValueError: If ``chunk_ids`` length does not match ``documents``.
        """
        if not documents:
            return []

        if chunk_ids is not None and len(chunk_ids) != len(documents):
            raise ValueError(
                f"chunk_ids length {len(chunk_ids)} must match documents {len(documents)}"
            )

        chunk_size = batch_size or self._ingestion_batch_size
        all_ids: list[str] = []
        global_idx = 0

        for start in range(0, len(documents), chunk_size):
            batch = documents[start : start + chunk_size]
            nodes: list[TextNode] = []
            for text, meta in batch:
                cid = (
                    chunk_ids[global_idx]
                    if chunk_ids is not None
                    else str(uuid4())
                )
                flat = meta.to_chroma_metadata()
                nodes.append(
                    TextNode(
                        id_=cid,
                        text=text,
                        metadata=flat,
                    )
                )
                global_idx += 1
            self.index.insert_nodes(nodes)
            all_ids.extend(n.node_id for n in nodes)

        return all_ids

    def keyword_search(
        self,
        keyword: str,
        top_k: int | None = None,
        metadata_where: dict[str, str | int | float | bool] | None = None,
    ) -> list[NodeWithScore]:
        """Full-text keyword search via Chroma ``where_document $contains``.

        Useful for exact entity lookups (names, emails, IDs) that semantic
        embeddings handle poorly. Results are returned as ``NodeWithScore``
        with ``score=1.0`` so callers can merge them with vector results.

        Args:
            keyword: Substring to search for in stored document text.
            top_k: Maximum results to return.
            metadata_where: Optional Chroma metadata equality filters.

        Returns:
            Matched nodes wrapped as ``NodeWithScore`` with score 1.0.
        """
        k = self._default_top_k if top_k is None else top_k
        get_kwargs: dict = {
            "where_document": {"$contains": keyword},
            "limit": k,
            "include": ["documents", "metadatas"],
        }
        if metadata_where:
            get_kwargs["where"] = metadata_where
        try:
            results = self.collection.get(**get_kwargs)
        except Exception:
            logger.exception("Keyword search failed for %r", keyword)
            return []

        hits: list[NodeWithScore] = []
        for doc_id, doc_text, meta in zip(
            results["ids"],
            results["documents"],
            results["metadatas"],
        ):
            node = TextNode(id_=doc_id, text=doc_text, metadata=meta or {})
            hits.append(NodeWithScore(node=node, score=1.0))
        return hits

    def hybrid_search(
        self,
        query: str,
        top_k: int | None = None,
        metadata_where: dict[str, str | int | float | bool] | None = None,
        min_similarity: float | None = None,
    ) -> list[NodeWithScore]:
        """Combined vector + keyword search.

        Runs semantic retrieval first. Only when semantic results don't fill
        all ``top_k`` slots does keyword search run to backfill the remaining
        positions.

        Args:
            query: Natural language query string.
            top_k: Total number of results to return.
            metadata_where: Optional metadata equality filters.
            min_similarity: Score floor for vector results.

        Returns:
            Merged, deduped list of scored nodes (semantic hits first,
            keyword backfill after).
        """
        k = self._default_top_k if top_k is None else top_k

        # 1. Semantic search
        vector_hits = self.retrieve(
            query, top_k=k, metadata_where=metadata_where,
            min_similarity=min_similarity,
        )

        # 2. If semantic filled all slots, return as-is
        if len(vector_hits) >= k:
            return vector_hits

        # 3. Keyword backfill for remaining slots
        remaining = k - len(vector_hits)
        clean_query = re.sub(r"[^\w\s]", "", query).strip()
        words = [w for w in clean_query.split() if len(w) >= 2]
        _STOP = {
            "can", "you", "give", "get", "the", "me", "my", "is", "are",
            "was", "were", "what", "who", "how", "does", "do", "did",
            "have", "has", "had", "will", "would", "could", "should",
            "from", "with", "about", "for", "this", "that", "there",
            "their", "find", "show", "list", "tell", "please",
        }
        content_words = [w for w in words if w.lower() not in _STOP]

        keyword_hits: list[NodeWithScore] = []
        # Try multi-word subphrases first (names like "Hiba Kassem")
        if len(content_words) >= 2:
            for i in range(len(content_words) - 1):
                phrase = f"{content_words[i]} {content_words[i + 1]}"
                keyword_hits.extend(
                    self.keyword_search(
                        phrase, top_k=remaining, metadata_where=metadata_where,
                    )
                )
        # Then individual words
        for word in content_words:
            if len(word) >= 3:
                keyword_hits.extend(
                    self.keyword_search(
                        word, top_k=remaining, metadata_where=metadata_where,
                    )
                )

        # 4. Merge: semantic first, then keyword backfill (deduped)
        seen_ids: set[str] = {h.node.node_id for h in vector_hits}
        merged = list(vector_hits)
        for hit in keyword_hits:
            nid = hit.node.node_id
            if nid not in seen_ids:
                seen_ids.add(nid)
                merged.append(hit)
            if len(merged) >= k:
                break
        return merged

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        metadata_where: dict[str, str | int | float | bool] | None = None,
        min_similarity: float | None = None,
    ) -> list[NodeWithScore]:
        """Semantic search with optional Chroma metadata filters and score floor.

        Args:
            query: Natural language query string.
            top_k: Number of chunks; defaults to ``3`` for lean context windows.
            metadata_where: Equality filters on metadata fields (Chroma ``where``
                document); combined with AND. Values must be Chroma-serializable
                scalars.
            min_similarity: When set, drop hits whose score is strictly below this
                value. Scores follow LlamaIndex + Chroma: ``exp(-L2_distance)``,
                so higher is better (see project overview ~0.4 groundedness).

        Returns:
            Scored nodes from LlamaIndex's vector retriever, optionally filtered.
        """
        k = self._default_top_k if top_k is None else top_k
        filters: MetadataFilters | None = None
        if metadata_where:
            filters = MetadataFilters(
                filters=[
                    MetadataFilter(key=str(key), value=value)
                    for key, value in metadata_where.items()
                ]
            )
        retriever = self.index.as_retriever(similarity_top_k=k, filters=filters)
        hits = retriever.retrieve(query)
        if min_similarity is None:
            return hits
        return [
            h
            for h in hits
            if h.score is not None and float(h.score) >= float(min_similarity)
        ]
