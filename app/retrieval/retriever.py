"""
retriever.py
------------
Similarity-based chunk retriever.

Responsibilities:
    - Accept a user question.
    - Embed the question.
    - Query ChromaDB for the top-k most similar chunks.
    - Return structured :class:`RetrievedChunk` objects.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from app.config.settings import settings
from app.embeddings.embedding_model import get_embedding_model
from app.utils.logger import get_logger
from app.vectorstore.chroma_manager import get_chroma_manager

log = get_logger("retrieval.retriever")


@dataclass
class RetrievedChunk:
    """
    A single document chunk returned from the vector store.

    Attributes:
        chunk_id:  Unique identifier of the chunk (matches the ChromaDB ``id``).
        text:      Raw text content of the chunk.
        score:     Cosine similarity score (1 = perfect match, 0 = orthogonal).
        source:    Source document name (e.g. ``"Academic Regulations"``).
        title:     Section or subsection title within the source document.
        metadata:  Full metadata dictionary as stored in ChromaDB.
    """

    chunk_id: str
    text: str
    score: float
    source: str = ""
    title: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def display_title(self) -> str:
        """Return a human-readable label combining source and title."""
        parts = [p for p in (self.source, self.title) if p]
        return " › ".join(parts) if parts else self.chunk_id


class Retriever:
    """
    Embeds user queries and retrieves the top-k most relevant chunks from
    ChromaDB using cosine similarity.

    Args:
        top_k: Number of chunks to retrieve (overrides ``settings.top_k``
               when provided).
    """

    def __init__(self, top_k: Optional[int] = None) -> None:
        self._top_k: int = top_k if top_k is not None else settings.top_k
        self._embedder = get_embedding_model()
        self._db = get_chroma_manager()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def retrieve(
        self,
        question: str,
        top_k: Optional[int] = None,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> tuple[List[RetrievedChunk], float]:
        """
        Embed *question* and return the nearest chunks from ChromaDB.

        Args:
            question:        The user's natural-language question.
            top_k:           Override the instance-level ``top_k`` for this call.
            metadata_filter: Optional ChromaDB ``where`` clause (see ChromaDB docs).

        Returns:
            A tuple of:
            - ``List[RetrievedChunk]``: Retrieved chunks ordered by descending
              cosine similarity.
            - ``float``: Retrieval wall-clock time in **milliseconds**.

        Raises:
            RuntimeError: If the ChromaDB collection is empty.
        """
        if not self._db.collection_exists():
            raise RuntimeError(
                "The ChromaDB collection is empty. "
                "Run `python app/ingest/ingest.py` first to index the knowledge base."
            )

        k = top_k if top_k is not None else self._top_k

        log.debug("Embedding query: %r", question[:80])
        t0 = time.perf_counter()

        query_vec: list[float] = self._embedder.encode_single(question).tolist()
        raw = self._db.similarity_search(
            query_embedding=query_vec,
            top_k=k,
            where=metadata_filter,
        )

        elapsed_ms = (time.perf_counter() - t0) * 1_000
        log.info("Similarity search completed in [green]%.0f ms[/]", elapsed_ms)

        chunks = self._parse_results(raw)
        log.info("Retrieved [bold]%d[/] chunk(s).", len(chunks))
        return chunks, elapsed_ms

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_results(raw: Dict[str, Any]) -> List[RetrievedChunk]:
        """
        Convert the raw ChromaDB query result dict into a list of
        :class:`RetrievedChunk` objects.

        ChromaDB returns results as parallel lists (one entry per hit)
        nested inside single-element outer lists (one per query embedding).
        We flatten the outer dimension here.

        Args:
            raw: Dict returned by :meth:`ChromaManager.similarity_search`.

        Returns:
            Ordered list of :class:`RetrievedChunk` instances.
        """
        ids = (raw.get("ids") or [[]])[0]
        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        dists = (raw.get("distances") or [[]])[0]

        chunks: List[RetrievedChunk] = []
        for chunk_id, doc, meta, dist in zip(ids, docs, metas, dists):
            meta = meta or {}
            # ChromaDB cosine distance → similarity: sim = 1 - dist
            score = max(0.0, 1.0 - float(dist))
            chunks.append(
                RetrievedChunk(
                    chunk_id=str(chunk_id),
                    text=str(doc),
                    score=score,
                    source=str(meta.get("source", "")),
                    title=str(meta.get("title", "")),
                    metadata=meta,
                )
            )

        # Ensure descending similarity order (ChromaDB already sorts by
        # distance ascending, but we verify just in case).
        chunks.sort(key=lambda c: c.score, reverse=True)
        return chunks
