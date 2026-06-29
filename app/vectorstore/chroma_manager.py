"""
chroma_manager.py
-----------------
ChromaDB persistence layer for the College RAG system.

Responsibilities:
    - Initialise a persistent ChromaDB client pointing at ``CHROMA_DB_PATH``.
    - Create or open the named collection.
    - Upsert document chunks (with embeddings and metadata).
    - Perform nearest-neighbour similarity search.
    - Expose collection statistics (count, etc.).
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import chromadb
from chromadb import Collection
from chromadb.config import Settings as ChromaSettings

from app.config.settings import settings
from app.utils.logger import get_logger

log = get_logger("vectorstore")

# ---------------------------------------------------------------------------
# Thread-safe singleton state
# ---------------------------------------------------------------------------
_lock = threading.Lock()
_instance: Optional["ChromaManager"] = None


class ChromaManager:
    """
    Wrapper around a persistent ChromaDB collection.

    Use :func:`get_chroma_manager` to obtain the shared instance.

    Attributes:
        db_path:         Absolute path to the ChromaDB directory.
        collection_name: Name of the active collection.
    """

    def __init__(self, db_path: Path, collection_name: str) -> None:
        self.db_path = db_path
        self.collection_name = collection_name

        db_path.mkdir(parents=True, exist_ok=True)

        log.info(
            "Initialising ChromaDB at [cyan]%s[/] (collection: %s) …",
            db_path,
            collection_name,
        )
        t0 = time.perf_counter()

        self._client = chromadb.PersistentClient(
            path=str(db_path),
            settings=ChromaSettings(anonymized_telemetry=False),
        )

        # get_or_create_collection handles both fresh and existing DBs.
        self._collection: Collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        elapsed = time.perf_counter() - t0
        log.info(
            "ChromaDB ready in [green]%.2f s[/] — %d chunks indexed.",
            elapsed,
            self._collection.count(),
        )

    # ------------------------------------------------------------------
    # Write API
    # ------------------------------------------------------------------

    def upsert_chunks(
        self,
        ids: List[str],
        embeddings: List[List[float]],
        documents: List[str],
        metadatas: List[Dict[str, Any]],
    ) -> None:
        """
        Upsert a batch of chunks into the collection.

        ``upsert`` semantics: if a chunk with the same ``id`` already exists
        it is overwritten; otherwise it is inserted.  This makes ingestion
        idempotent — running the ingestion pipeline twice is safe.

        Args:
            ids:        Unique string IDs for each chunk.
            embeddings: Corresponding embedding vectors (list of float lists).
            documents:  Raw text of each chunk.
            metadatas:  Arbitrary key/value metadata per chunk.

        Raises:
            ValueError: If the four lists have different lengths.
        """
        lengths = {len(ids), len(embeddings), len(documents), len(metadatas)}
        if len(lengths) != 1:
            raise ValueError(
                f"ids, embeddings, documents, and metadatas must all have the "
                f"same length. Got: ids={len(ids)}, embeddings={len(embeddings)}, "
                f"documents={len(documents)}, metadatas={len(metadatas)}"
            )

        log.debug("Upserting %d chunks into collection '%s'.", len(ids), self.collection_name)
        self._collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )
        log.debug("Upsert complete. Collection now has %d chunks.", self._collection.count())

    # ------------------------------------------------------------------
    # Read API
    # ------------------------------------------------------------------

    def similarity_search(
        self,
        query_embedding: List[float],
        top_k: int = 10,
        where: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Perform cosine-similarity search against the collection.

        Args:
            query_embedding: Dense query vector (must match stored dimension).
            top_k:           Number of nearest neighbours to return.
            where:           Optional ChromaDB metadata filter expression.

        Returns:
            Raw ChromaDB query result dict with keys ``ids``, ``documents``,
            ``metadatas``, and ``distances``.
        """
        log.debug("Running similarity search (top_k=%d) …", top_k)
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self._collection.count() or 1),
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        return results

    def count(self) -> int:
        """Return the total number of chunks stored in the collection."""
        return self._collection.count()

    def collection_exists(self) -> bool:
        """Return True if the collection contains at least one chunk."""
        return self._collection.count() > 0

    def delete_collection(self) -> None:
        """
        Permanently delete the collection and all its data.

        Use only for testing or re-indexing from scratch.
        """
        log.warning("Deleting collection '%s' — all indexed data will be lost!", self.collection_name)
        self._client.delete_collection(self.collection_name)
        # Re-create an empty collection so the manager stays usable.
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )


# ---------------------------------------------------------------------------
# Factory / singleton accessor
# ---------------------------------------------------------------------------


def get_chroma_manager() -> ChromaManager:
    """
    Return the process-wide :class:`ChromaManager` singleton.

    The client is created on the first call; subsequent calls return the
    cached instance.  Thread-safe via double-checked locking.

    Returns:
        The shared :class:`ChromaManager` instance.
    """
    global _instance

    if _instance is not None:
        return _instance

    with _lock:
        if _instance is None:
            _instance = ChromaManager(
                db_path=settings.chroma_db_dir,
                collection_name=settings.chroma_collection_name,
            )
    return _instance
