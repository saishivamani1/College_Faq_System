"""
chat.py
-------
Terminal entry-point for the Anurag University AI Assistant.

This module:
    1. Loads all heavy components (embedding model, reranker, LLM, ChromaDB).
    2. Displays the startup banner.
    3. Enters an interactive Read-Eval-Print Loop (REPL) until the user
       types ``exit`` or ``quit``.
    4. For each question, invokes the RAG pipeline and renders the result
       using the Rich formatter helpers.

Usage::

    python chat.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Ensure the project root is on sys.path when run directly.
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rich.console import Console
from rich.prompt import Prompt

from app.config.settings import settings
from app.utils.formatter import (
    console,
    print_answer,
    print_banner,
    print_error,
    print_goodbye,
    print_no_answer,
    print_question,
    print_ready,
    print_retrieved_chunks,
    print_searching,
    print_sources,
    print_timing,
    print_warning,
)
from app.utils.logger import get_logger

log = get_logger("chat")


# ---------------------------------------------------------------------------
# Startup loader
# ---------------------------------------------------------------------------


def _load_components() -> "RAGPipeline":  # noqa: F821
    """
    Load all heavy components sequentially and return an initialised pipeline.

    Provides user-visible progress feedback for each loading stage.

    Returns:
        A ready-to-use :class:`~app.rag.pipeline.RAGPipeline` instance.
    """
    # Inline imports here so that import errors surface with clear messages.
    from app.embeddings.embedding_model import get_embedding_model  # noqa: PLC0415
    from app.llm.hf_model import get_llm  # noqa: PLC0415
    from app.rag.pipeline import RAGPipeline  # noqa: PLC0415
    from app.vectorstore.chroma_manager import get_chroma_manager  # noqa: PLC0415

    console.print()
    console.print("  [dim]Loading Embedding Model …[/dim]")
    get_embedding_model()

    console.print("  [dim]Loading Reranker …[/dim]")
    from app.retrieval.reranker import get_reranker  # noqa: PLC0415
    get_reranker()

    console.print("  [dim]Loading LLM …[/dim]")
    get_llm()

    console.print("  [dim]Connecting to ChromaDB …[/dim]")
    db = get_chroma_manager()

    if not db.collection_exists():
        print_warning(
            "ChromaDB collection is empty. "
            "Run  [bold]python app/ingest/ingest.py[/bold]  to index the knowledge base first."
        )

    pipeline = RAGPipeline()
    return pipeline


# ---------------------------------------------------------------------------
# REPL
# ---------------------------------------------------------------------------


def main() -> None:
    """
    Main entry-point for the terminal chatbot.

    Loads all components, then enters an interactive loop prompting the
    user for questions.  Exits cleanly when the user types ``exit`` or
    ``quit``.
    """
    print_banner()

    try:
        pipeline = _load_components()
    except Exception as exc:  # noqa: BLE001
        print_error(f"Failed to load components:\n{exc}")
        log.exception("Fatal startup error.")
        sys.exit(1)

    print_ready()

    while True:
        try:
            # Use Rich Prompt for a styled input line.
            question = Prompt.ask("[bold cyan]You[/]").strip()
        except (EOFError, KeyboardInterrupt):
            # Ctrl-D or Ctrl-C → graceful exit.
            print_goodbye()
            break

        if not question:
            continue

        if question.lower() in {"exit", "quit", "q", "bye"}:
            print_goodbye()
            break

        # ---- Display question ----------------------------------------- #
        print_question(question)
        print_searching()

        # ---- Run RAG pipeline ----------------------------------------- #
        try:
            response = pipeline.run(question)
        except Exception as exc:  # noqa: BLE001
            log.exception("Pipeline error for question: %r", question)
            print_error(f"An unexpected error occurred:\n{exc}")
            continue

        # ---- Display retrieved chunk names ---------------------------- #
        if response.chunks:
            chunk_labels = [c.display_title for c in response.chunks]
            print_retrieved_chunks(chunk_labels)

        # ---- Display answer ------------------------------------------- #
        if response.is_refusal or not response.answer.strip():
            print_no_answer()
        else:
            print_answer(response.answer)

        # ---- Display citations ---------------------------------------- #
        if response.sources and not response.is_refusal:
            print_sources(response.sources)

        # ---- Display timing ------------------------------------------- #
        print_timing(
            retrieval_ms=response.retrieval_ms,
            generation_s=response.generation_s,
        )


# ---------------------------------------------------------------------------
# Guard
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    main()
