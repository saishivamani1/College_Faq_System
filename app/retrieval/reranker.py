"""
reranker.py
-----------
Cross-encoder reranker using BAAI/bge-reranker-large (or any compatible model).

Responsibilities:
    - Load a ``sentence_transformers.CrossEncoder`` model once.
    - Score every (query, chunk) pair.
    - Return the top-N chunks sorted by reranker score descending.
"""

from __future__ import annotations

import threading
import time
from typing import List, Optional

from sentence_transformers import CrossEncoder

from app.config.settings import settings
from app.retrieval.retriever import RetrievedChunk
from app.utils.logger import get_logger

log = get_logger("retrieval.reranker")

# ---------------------------------------------------------------------------
# Thread-safe singleton state
# ---------------------------------------------------------------------------
_lock = threading.Lock()
_instance: Optional["Reranker"] = None


class Reranker:
    """
    Wraps a ``CrossEncoder`` to rerank a list of :class:`RetrievedChunk` objects.

    Use :func:`get_reranker` to obtain the shared singleton instance.

    Attributes:
        model_name: The Hugging Face model ID of the cross-encoder.
        device:     Compute device (``"cuda"`` or ``"cpu"``).
    """

    def __init__(self, model_name: str, device: str) -> None:
        self.model_name = model_name
        self.device = device

        log.info("Loading reranker [bold]%s[/] on %s …", model_name, device)
        t0 = time.perf_counter()
        self._model = CrossEncoder(model_name=model_name, device=device)
        elapsed = time.perf_counter() - t0
        log.info("Reranker loaded in [green]%.2f s[/]", elapsed)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def rerank(
        self,
        query: str,
        chunks: List[RetrievedChunk],
        top_n: Optional[int] = None,
    ) -> List[RetrievedChunk]:
        """
        Score each (query, chunk-text) pair and return the top-N results.

        Args:
            query:  The user's original question.
            chunks: Candidate chunks to rerank (typically the top-K from
                    the retriever).
            top_n:  How many chunks to return after reranking.  Defaults to
                    ``settings.final_context``.

        Returns:
            A list of :class:`RetrievedChunk` objects sorted by reranker
            score descending, trimmed to ``top_n`` entries.  The
            ``chunk.score`` field is updated in-place with the new score.

        Raises:
            ValueError: If *chunks* is empty.
        """
        if not chunks:
            raise ValueError("Cannot rerank an empty list of chunks.")

        n = top_n if top_n is not None else settings.final_context

        pairs = [(query, chunk.text) for chunk in chunks]

        log.debug("Reranking %d candidate(s) → top %d …", len(chunks), n)
        t0 = time.perf_counter()
        scores: list[float] = self._model.predict(pairs).tolist()
        elapsed = time.perf_counter() - t0
        log.debug("Reranking completed in %.3f s", elapsed)

        # Update scores and sort descending.
        for chunk, score in zip(chunks, scores):
            chunk.score = float(score)

        ranked = sorted(chunks, key=lambda c: c.score, reverse=True)
        return ranked[:n]


# ---------------------------------------------------------------------------
# Factory / singleton accessor
# ---------------------------------------------------------------------------


def get_reranker() -> Reranker:
    """
    Return the process-wide :class:`Reranker` singleton.

    Thread-safe via double-checked locking.

    Returns:
        The shared :class:`Reranker` instance.
    """
    global _instance

    if _instance is not None:
        return _instance

    with _lock:
        if _instance is None:
            _instance = Reranker(
                model_name=settings.reranker_model,
                device=settings.device,
            )
    return _instance
