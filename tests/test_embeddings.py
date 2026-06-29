"""
test_embeddings.py
------------------
Unit tests for the EmbeddingModel singleton.
"""

from __future__ import annotations

import numpy as np
import pytest


class TestEmbeddingModel:
    """Tests for app.embeddings.embedding_model."""

    def test_encode_single_returns_1d_array(self, embedding_model):
        vec = embedding_model.encode_single("What is the attendance policy?")
        assert isinstance(vec, np.ndarray)
        assert vec.ndim == 1
        assert vec.shape[0] == embedding_model.dimension

    def test_encode_batch_returns_2d_array(self, embedding_model):
        texts = ["Hello world", "Attendance policy", "Hostel fee structure"]
        vecs = embedding_model.encode(texts)
        assert isinstance(vecs, np.ndarray)
        assert vecs.ndim == 2
        assert vecs.shape == (len(texts), embedding_model.dimension)

    def test_encode_empty_raises(self, embedding_model):
        with pytest.raises(ValueError, match="empty"):
            embedding_model.encode([])

    def test_vectors_are_normalised(self, embedding_model):
        """With normalize=True the L2 norm of each vector should be ~1.0."""
        vecs = embedding_model.encode(["some test text"])
        norms = np.linalg.norm(vecs, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-5)

    def test_singleton_is_same_object(self, embedding_model):
        from app.embeddings.embedding_model import get_embedding_model

        m1 = get_embedding_model()
        m2 = get_embedding_model()
        assert m1 is m2
