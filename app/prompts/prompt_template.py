"""
prompt_template.py
------------------
Prompt construction for the College RAG system.

This module owns the single source-of-truth for the system prompt and
the context-injection format.  The LLM module and pipeline import from
here — no prompt strings live anywhere else in the codebase.

Design constraints enforced by the prompt:
    1. Answer ONLY from the provided context — never hallucinate.
    2. If the answer is not present, return the standard refusal phrase.
    3. Always cite the source documents used.
    4. Keep answers concise and factual.
"""

from __future__ import annotations

from typing import List

from app.retrieval.retriever import RetrievedChunk


# ---------------------------------------------------------------------------
# System instruction (model-agnostic)
# ---------------------------------------------------------------------------

SYSTEM_INSTRUCTION: str = """You are an AI Academic Assistant for Anurag University.

RULES (follow strictly):
1. Answer ONLY using the information provided in the CONTEXT section below.
2. Do NOT fabricate, infer, or guess any facts that are not explicitly stated in the context.
3. If the answer cannot be found in the context, respond with exactly:
   "I could not find this information in the university knowledge base."
4. Always be precise, concise, and factual.
5. Do not repeat the question back to the user.
6. Never produce content that is harmful, offensive, or irrelevant to the university.
"""


# ---------------------------------------------------------------------------
# Context block template
# ---------------------------------------------------------------------------

_CONTEXT_HEADER: str = "=== CONTEXT ==="
_CONTEXT_CHUNK_TEMPLATE: str = (
    "[Chunk {idx}]\n"
    "Source : {source}\n"
    "Section: {title}\n"
    "ID     : {chunk_id}\n"
    "---\n"
    "{text}\n"
)
_CONTEXT_FOOTER: str = "=== END OF CONTEXT ==="


def _build_context_block(chunks: List[RetrievedChunk]) -> str:
    """
    Format retrieved chunks into a single context string for the prompt.

    Args:
        chunks: Reranked list of :class:`RetrievedChunk` objects.

    Returns:
        A formatted multi-line string containing all chunk contents.
    """
    parts: List[str] = [_CONTEXT_HEADER]
    for idx, chunk in enumerate(chunks, start=1):
        parts.append(
            _CONTEXT_CHUNK_TEMPLATE.format(
                idx=idx,
                source=chunk.source or "Unknown",
                title=chunk.title or "—",
                chunk_id=chunk.chunk_id,
                text=chunk.text.strip(),
            )
        )
    parts.append(_CONTEXT_FOOTER)
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def build_prompt(question: str, chunks: List[RetrievedChunk]) -> str:
    """
    Build the final prompt string to pass to the LLM.

    The prompt follows the structure expected by instruction-tuned models
    (Qwen, Gemma, Mistral, Llama, TinyLlama) without relying on
    model-specific chat templates.  If you switch to a model that supports
    the ``apply_chat_template`` method you can adapt this function
    accordingly.

    Args:
        question: The user's raw question string.
        chunks:   Reranked list of context chunks (typically top-5).

    Returns:
        A fully-formatted prompt string ready for the LLM.

    Raises:
        ValueError: If *question* is empty or *chunks* is empty.
    """
    if not question.strip():
        raise ValueError("Question must not be empty.")
    if not chunks:
        raise ValueError("At least one context chunk must be provided.")

    context_block = _build_context_block(chunks)

    prompt = (
        f"{SYSTEM_INSTRUCTION}\n\n"
        f"{context_block}\n\n"
        f"=== QUESTION ===\n{question.strip()}\n\n"
        f"=== ANSWER ===\n"
    )
    return prompt


def no_context_prompt(question: str) -> str:
    """
    Build a minimal prompt for the edge case where no chunks were retrieved.

    The LLM is instructed to produce the standard refusal response.

    Args:
        question: The user's question (for context only — not answered).

    Returns:
        A formatted prompt string.
    """
    return (
        f"{SYSTEM_INSTRUCTION}\n\n"
        "=== CONTEXT ===\n"
        "[No relevant context was found in the knowledge base.]\n"
        "=== END OF CONTEXT ===\n\n"
        f"=== QUESTION ===\n{question.strip()}\n\n"
        "=== ANSWER ===\n"
    )


# ---------------------------------------------------------------------------
# Refusal sentinel — used by the pipeline to detect no-answer responses.
# ---------------------------------------------------------------------------

REFUSAL_PHRASE: str = (
    "I could not find this information in the university knowledge base."
)
