"""
test_pipeline.py
----------------
Unit tests for the RAGPipeline.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from app.prompts.prompt_template import REFUSAL_PHRASE
from app.rag.pipeline import RAGPipeline, RAGResponse
from app.retrieval.retriever import RetrievedChunk


def _make_chunk(idx: int = 0) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"chunk_{idx}",
        text=f"Sample text content {idx}",
        score=0.9 - idx * 0.1,
        source="Academic Regs",
        title=f"Section {idx}",
    )


class TestRAGResponse:
    def test_sources_deduplication(self):
        chunk = _make_chunk(0)
        response = RAGResponse(
            question="q",
            answer="a",
            chunks=[chunk, chunk],  # Same chunk twice.
        )
        assert len(response.sources) == 1

    def test_sources_contain_expected_keys(self):
        response = RAGResponse(
            question="q",
            answer="a",
            chunks=[_make_chunk(0)],
        )
        src = response.sources[0]
        assert "source" in src
        assert "title" in src
        assert "chunk_id" in src


class TestRAGPipeline:
    """Pipeline integration tests with all heavy dependencies mocked."""

    def _build_pipeline(self):
        with (
            patch("app.rag.pipeline.Retriever") as MockRetriever,
            patch("app.rag.pipeline.get_reranker") as mock_reranker,
            patch("app.rag.pipeline.get_llm") as mock_llm,
        ):
            pipeline = RAGPipeline(top_k=10, final_context=5)
            return pipeline, MockRetriever, mock_reranker, mock_llm

    def test_empty_question_raises(self):
        with (
            patch("app.rag.pipeline.Retriever"),
            patch("app.rag.pipeline.get_reranker"),
            patch("app.rag.pipeline.get_llm"),
        ):
            pipeline = RAGPipeline()
            with pytest.raises(ValueError, match="empty"):
                pipeline.run("   ")

    def test_run_returns_refusal_when_no_chunks(self):
        """When retriever returns empty list, pipeline should return refusal."""
        with (
            patch("app.rag.pipeline.Retriever") as MockRetriever,
            patch("app.rag.pipeline.get_reranker"),
            patch("app.rag.pipeline.get_llm"),
        ):
            mock_retriever_instance = MagicMock()
            mock_retriever_instance.retrieve.return_value = ([], 50.0)
            MockRetriever.return_value = mock_retriever_instance

            pipeline = RAGPipeline()
            response = pipeline.run("What is the fee?")

            assert response.is_refusal is True
            assert REFUSAL_PHRASE in response.answer

    def test_run_returns_answer_with_sources(self):
        """Happy-path: retriever returns chunks, LLM returns an answer."""
        chunks = [_make_chunk(i) for i in range(3)]
        with (
            patch("app.rag.pipeline.Retriever") as MockRetriever,
            patch("app.rag.pipeline.get_reranker") as mock_get_reranker,
            patch("app.rag.pipeline.get_llm") as mock_get_llm,
        ):
            # Mock retriever.
            mock_retriever_instance = MagicMock()
            mock_retriever_instance.retrieve.return_value = (chunks, 80.0)
            MockRetriever.return_value = mock_retriever_instance

            # Mock reranker.
            mock_reranker_instance = MagicMock()
            mock_reranker_instance.rerank.return_value = chunks[:2]
            mock_get_reranker.return_value = mock_reranker_instance

            # Mock LLM.
            mock_llm_instance = MagicMock()
            mock_llm_instance.generate.return_value = ("The fee is 50,000.", 1.5)
            mock_get_llm.return_value = mock_llm_instance

            pipeline = RAGPipeline()
            response = pipeline.run("What is the hostel fee?")

            assert response.answer == "The fee is 50,000."
            assert response.is_refusal is False
            assert response.retrieval_ms == 80.0
            assert response.generation_s == 1.5
            assert len(response.sources) == 2
