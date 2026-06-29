"""
embedding_model.py
------------------
Singleton wrapper around a Sentence-Transformers embedding model.

Responsibilities:
    - Load the model once and cache the instance for the process lifetime.
    - Encode arbitrary text into dense vectors.
    - Respect the device setting from :mod:`app.config.settings`.
"""

from __future__ import annotations

import threading
import time
from typing import List, Optional

import numpy as np
from sentence_transformers import SentenceTransformer

from app.config.settings import settings
from app.utils.logger import get_logger

log = get_logger("embeddings")

# ---------------------------------------------------------------------------
# Thread-safe singleton state
# ---------------------------------------------------------------------------
_lock = threading.Lock()
_instance: Optional["EmbeddingModel"] = None


class EmbeddingModel:
    """
    Thread-safe singleton that wraps a ``SentenceTransformer`` model.

    Use :func:`get_embedding_model` to obtain the shared instance rather
    than instantiating this class directly.

    Attributes:
        model_name: The Hugging Face model ID used for embeddings.
        device: The compute device (``"cuda"`` or ``"cpu"``).
        dimension: Embedding dimension reported by the loaded model.
    """

    def __init__(self, model_name: str, device: str) -> None:
        self.model_name: str = model_name
        self.device: str = device

        log.info("Loading embedding model [bold]%s[/] on %s …", model_name, device)
        t0 = time.perf_counter()
        self._model = SentenceTransformer(model_name, device=device)
        elapsed = time.perf_counter() - t0
        log.info("Embedding model loaded in [green]%.2f s[/]", elapsed)

        # Cache the output dimension so callers can read it cheaply.
        self.dimension: int = self._model.get_sentence_embedding_dimension()
        log.debug("Embedding dimension: %d", self.dimension)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def encode(
        self,
        texts: List[str],
        *,
        batch_size: int = 32,
        show_progress: bool = False,
        normalize: bool = True,
    ) -> np.ndarray:
        """
        Encode a list of strings into a 2-D numpy array of embeddings.

        Args:
            texts: List of input strings to embed.
            batch_size: Number of texts to encode per forward pass.
            show_progress: If True, display a progress bar (useful for ingestion).
            normalize: If True, L2-normalise the output vectors (recommended for
                       cosine similarity search).

        Returns:
            ``np.ndarray`` of shape ``(len(texts), dimension)`` with ``float32``
            dtype.

        Raises:
            ValueError: If ``texts`` is empty.
        """
        if not texts:
            raise ValueError("Cannot encode an empty list of texts.")

        log.debug("Encoding %d text(s) (batch_size=%d)", len(texts), batch_size)
        t0 = time.perf_counter()

        vectors: np.ndarray = self._model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=normalize,
            convert_to_numpy=True,
        )

        elapsed = time.perf_counter() - t0
        log.debug("Encoding done in %.3f s", elapsed)
        return vectors

    def encode_single(self, text: str) -> np.ndarray:
        """
        Convenience wrapper to encode a single string.

        Args:
            text: The string to embed.

        Returns:
            1-D ``np.ndarray`` of shape ``(dimension,)``.
        """
        return self.encode([text])[0]


# ---------------------------------------------------------------------------
# Factory / singleton accessor
# ---------------------------------------------------------------------------


def get_embedding_model() -> EmbeddingModel:
    """
    Return the process-wide :class:`EmbeddingModel` singleton.

    The model is created on the first call, subsequent calls return the cached
    instance.  This function is thread-safe.

    Returns:
        The shared :class:`EmbeddingModel` instance.
    """
    global _instance

    if _instance is not None:
        return _instance

    with _lock:
        # Double-checked locking to avoid a race between threads.
        if _instance is None:
            _instance = EmbeddingModel(
                model_name=settings.embedding_model,
                device=settings.device,
            )
    return _instance
