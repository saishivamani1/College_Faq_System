"""
pipeline.py
-----------
Main RAG pipeline — orchestrates the full question-answering workflow.

Pipeline steps:
    1. Receive user question.
    2. Embed the question (Sentence Transformer).
    3. Retrieve top-K chunks from ChromaDB (cosine similarity).
    4. Rerank the top-K to top-N using the cross-encoder.
    5. Build the prompt (system instruction + context + question).
    6. Generate the answer using the Hugging Face LLM.
    7. Return a structured :class:`RAGResponse`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional

from app.config.settings import settings
from app.llm.hf_model import HFModel, get_llm
from app.prompts.prompt_template import (
    REFUSAL_PHRASE,
    build_prompt,
    no_context_prompt,
)
from app.retrieval.retriever import RetrievedChunk, Retriever
from app.retrieval.reranker import Reranker, get_reranker
from app.utils.logger import get_logger

log = get_logger("rag.pipeline")


# ---------------------------------------------------------------------------
# Response model
# ---------------------------------------------------------------------------


@dataclass
class RAGResponse:
    """
    Structured result returned by :meth:`RAGPipeline.run`.

    Attributes:
        question:       The original user question.
        answer:         The LLM-generated answer string.
        chunks:         Top-N reranked context chunks used for generation.
        retrieval_ms:   Retrieval wall-clock time in milliseconds.
        generation_s:   LLM generation wall-clock time in seconds.
        is_refusal:     True if the LLM returned the standard refusal phrase.
    """

    question: str
    answer: str
    chunks: List[RetrievedChunk] = field(default_factory=list)
    retrieval_ms: float = 0.0
    generation_s: float = 0.0
    is_refusal: bool = False

    @property
    def sources(self) -> List[dict]:
        """
        Extract citation metadata from the context chunks.

        Returns:
            A list of dicts suitable for display, containing ``source``,
            ``title``, and ``chunk_id`` keys.
        """
        seen: set[str] = set()
        citations: List[dict] = []
        for chunk in self.chunks:
            key = chunk.chunk_id
            if key not in seen:
                seen.add(key)
                citations.append(
                    {
                        "source": chunk.source,
                        "title": chunk.title,
                        "chunk_id": chunk.chunk_id,
                    }
                )
        return citations


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


class RAGPipeline:
    """
    Full retrieval-augmented generation pipeline.

    This class is the single integration point between the retriever,
    reranker, prompt builder, and LLM.  Instantiate once at startup
    and call :meth:`run` for each user query.

    Args:
        top_k:         Number of chunks to retrieve before reranking.
                       Defaults to ``settings.top_k``.
        final_context: Number of chunks to keep after reranking.
                       Defaults to ``settings.final_context``.
    """

    def __init__(
        self,
        top_k: Optional[int] = None,
        final_context: Optional[int] = None,
    ) -> None:
        self._top_k: int = top_k if top_k is not None else settings.top_k
        self._final_context: int = (
            final_context if final_context is not None else settings.final_context
        )

        log.info(
            "Initialising RAG pipeline (top_k=%d → final_context=%d) …",
            self._top_k,
            self._final_context,
        )

        self._retriever: Retriever = Retriever(top_k=self._top_k)
        self._reranker: Reranker = get_reranker()
        self._llm: HFModel = get_llm()

        log.info("RAG pipeline ready.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, question: str) -> RAGResponse:
        """
        Execute the full RAG pipeline for a single user question.

        Args:
            question: The user's natural-language question.

        Returns:
            A :class:`RAGResponse` containing the answer, source chunks,
            and timing metrics.

        Raises:
            ValueError: If *question* is blank.
        """
        if not question.strip():
            raise ValueError("Question must not be empty.")

        log.info("RAG pipeline triggered for question: %r", question[:120])

        # ------------------------------------------------------------------ #
        # Step 1 – Retrieve                                                    #
        # ------------------------------------------------------------------ #
        try:
            candidates, retrieval_ms = self._retriever.retrieve(
                question=question,
                top_k=self._top_k,
            )
        except RuntimeError as exc:
            log.error("Retrieval failed: %s", exc)
            return RAGResponse(
                question=question,
                answer=REFUSAL_PHRASE,
                retrieval_ms=0.0,
                generation_s=0.0,
                is_refusal=True,
            )

        if not candidates:
            log.warning("No chunks retrieved — returning refusal response.")
            return RAGResponse(
                question=question,
                answer=REFUSAL_PHRASE,
                retrieval_ms=retrieval_ms,
                generation_s=0.0,
                is_refusal=True,
            )

        # ------------------------------------------------------------------ #
        # Step 2 – Rerank                                                      #
        # ------------------------------------------------------------------ #
        top_chunks: List[RetrievedChunk] = self._reranker.rerank(
            query=question,
            chunks=candidates,
            top_n=self._final_context,
        )
        log.info(
            "Reranking complete. Using top %d / %d chunk(s).",
            len(top_chunks),
            len(candidates),
        )

        # ------------------------------------------------------------------ #
        # Step 3 – Build Prompt                                                #
        # ------------------------------------------------------------------ #
        prompt = build_prompt(question=question, chunks=top_chunks)
        log.debug("Prompt built (%d chars).", len(prompt))

        # ------------------------------------------------------------------ #
        # Step 4 – Generate                                                    #
        # ------------------------------------------------------------------ #
        try:
            answer, generation_s = self._llm.generate(prompt=prompt)
        except RuntimeError as exc:
            log.error("LLM generation failed: %s", exc)
            answer = REFUSAL_PHRASE
            generation_s = 0.0

        is_refusal = REFUSAL_PHRASE.lower() in answer.lower()

        log.info(
            "Pipeline done. retrieval=%.0f ms, generation=%.2f s, is_refusal=%s",
            retrieval_ms,
            generation_s,
            is_refusal,
        )

        return RAGResponse(
            question=question,
            answer=answer,
            chunks=top_chunks,
            retrieval_ms=retrieval_ms,
            generation_s=generation_s,
            is_refusal=is_refusal,
        )
