"""
test_retriever.py
-----------------
Unit tests for the Retriever using a mock ChromaDB.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from app.retrieval.retriever import RetrievedChunk, Retriever


class TestRetrievedChunk:
    """Tests for the RetrievedChunk dataclass."""

    def test_display_title_with_source_and_title(self):
        chunk = RetrievedChunk(
            chunk_id="abc123",
            text="some text",
            score=0.9,
            source="Academic Regulations",
            title="Attendance Policy",
        )
        assert chunk.display_title == "Academic Regulations › Attendance Policy"

    def test_display_title_falls_back_to_chunk_id(self):
        chunk = RetrievedChunk(chunk_id="abc123", text="text", score=0.5)
        assert chunk.display_title == "abc123"

    def test_score_clamped_above_zero(self):
        """Cosine distance > 1 should not yield a negative score."""
        raw = {
            "ids": [["id1"]],
            "documents": [["text"]],
            "metadatas": [[{"source": "S", "title": "T"}]],
            "distances": [[1.5]],
        }
        chunks = Retriever._parse_results(raw)
        assert chunks[0].score >= 0.0

    def test_parse_results_ordering(self):
        """Chunks should be sorted descending by similarity score."""
        raw = {
            "ids": [["a", "b", "c"]],
            "documents": [["t1", "t2", "t3"]],
            "metadatas": [[{}, {}, {}]],
            "distances": [[0.5, 0.1, 0.8]],
        }
        chunks = Retriever._parse_results(raw)
        scores = [c.score for c in chunks]
        assert scores == sorted(scores, reverse=True)


class TestRetriever:
    """Integration-style tests for Retriever.retrieve() with mocked deps."""

    def test_retrieve_raises_when_collection_empty(self):
        with (
            patch("app.retrieval.retriever.get_embedding_model") as mock_emb,
            patch("app.retrieval.retriever.get_chroma_manager") as mock_db,
        ):
            mock_db.return_value.collection_exists.return_value = False
            retriever = Retriever(top_k=5)
            with pytest.raises(RuntimeError, match="empty"):
                retriever.retrieve("some question")

    def test_retrieve_returns_chunks_and_timing(self):
        with (
            patch("app.retrieval.retriever.get_embedding_model") as mock_emb,
            patch("app.retrieval.retriever.get_chroma_manager") as mock_db,
        ):
            # Set up mock embedder.
            mock_embedder = MagicMock()
            mock_embedder.encode_single.return_value = np.zeros(1024, dtype=np.float32)
            mock_emb.return_value = mock_embedder

            # Set up mock DB.
            mock_manager = MagicMock()
            mock_manager.collection_exists.return_value = True
            mock_manager.similarity_search.return_value = {
                "ids": [["id1", "id2"]],
                "documents": [["text one", "text two"]],
                "metadatas": [
                    [
                        {"source": "Src1", "title": "T1"},
                        {"source": "Src2", "title": "T2"},
                    ]
                ],
                "distances": [[0.1, 0.3]],
            }
            mock_db.return_value = mock_manager

            retriever = Retriever(top_k=5)
            chunks, elapsed_ms = retriever.retrieve("What is the fee?")

            assert len(chunks) == 2
            assert isinstance(elapsed_ms, float)
            assert elapsed_ms >= 0.0
            assert chunks[0].score >= chunks[1].score  # sorted descending
