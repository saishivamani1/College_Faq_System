"""
formatter.py
------------
Rich-based terminal formatting utilities for the College RAG chatbot.

Provides helpers to render:
    - Startup banners
    - User question panels
    - Retrieval status
    - Answer panels with citations
    - Timing summary tables
    - Error and warning messages
"""

from __future__ import annotations

from typing import Sequence

from rich import print as rprint
from rich.columns import Columns
from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text
from rich import box

# ---------------------------------------------------------------------------
# Module-level shared console — use a single instance for consistent width.
# ---------------------------------------------------------------------------
console = Console(highlight=False)


# ---------------------------------------------------------------------------
# Banner
# ---------------------------------------------------------------------------


def print_banner() -> None:
    """Print the startup banner for the chatbot session."""
    banner = Text(justify="center")
    banner.append("\n🎓  Anurag University AI Assistant\n", style="bold cyan")
    banner.append("Powered by RAG · ChromaDB · Hugging Face\n", style="dim")
    console.print(Panel(banner, border_style="bright_cyan", padding=(0, 4)))


def print_ready() -> None:
    """Print a ready indicator after all models are loaded."""
    console.print()
    console.print("  [bold green]✓[/] Embedding model loaded")
    console.print("  [bold green]✓[/] LLM loaded")
    console.print("  [bold green]✓[/] ChromaDB loaded")
    console.print()
    console.print(
        Panel("[bold green]Ready! Type your question below.[/]", border_style="green")
    )
    console.print()


# ---------------------------------------------------------------------------
# Question
# ---------------------------------------------------------------------------


def print_question(question: str) -> None:
    """Render the user's question in a styled panel."""
    console.print()
    console.print(
        Panel(
            Text(question, style="bold white"),
            title="[bold yellow]❓ Your Question[/]",
            border_style="yellow",
            padding=(0, 2),
        )
    )


# ---------------------------------------------------------------------------
# Retrieval Progress
# ---------------------------------------------------------------------------


def print_searching() -> None:
    """Print a 'Searching…' indicator."""
    console.print("  [cyan]⟳[/]  [italic]Searching knowledge base…[/]")


def print_retrieved_chunks(chunk_titles: Sequence[str]) -> None:
    """
    Print a list of retrieved chunk sources as coloured checkmarks.

    Args:
        chunk_titles: Display titles / source names of the retrieved chunks.
    """
    console.print()
    console.print(Rule("[bold cyan]Retrieved Chunks[/]", style="cyan"))
    for title in chunk_titles:
        console.print(f"  [bold green]✓[/]  {title}")
    console.print()


# ---------------------------------------------------------------------------
# Answer
# ---------------------------------------------------------------------------


def print_answer(answer: str) -> None:
    """Render the LLM answer in a styled panel."""
    console.print(Rule("[bold green]Answer[/]", style="green"))
    console.print()
    console.print(f"  {answer}")
    console.print()


# ---------------------------------------------------------------------------
# Citations / Sources
# ---------------------------------------------------------------------------


def print_sources(sources: Sequence[dict]) -> None:
    """
    Render source citations in a formatted Rich table.

    Args:
        sources: A list of dicts, each containing at minimum:
                 ``source``, ``title`` (optional), ``chunk_id`` (optional).
    """
    console.print(Rule("[bold magenta]Sources[/]", style="magenta"))
    table = Table(
        box=box.SIMPLE_HEAD,
        show_header=True,
        header_style="bold magenta",
        show_lines=False,
        expand=True,
    )
    table.add_column("#", style="dim", width=4, justify="right")
    table.add_column("Source", style="cyan", min_width=20)
    table.add_column("Title / Section", style="white", min_width=24)
    table.add_column("Chunk ID", style="dim", min_width=14)

    for idx, src in enumerate(sources, start=1):
        table.add_row(
            str(idx),
            src.get("source", "—"),
            src.get("title", "—"),
            src.get("chunk_id", "—"),
        )

    console.print(table)


# ---------------------------------------------------------------------------
# Timing Summary
# ---------------------------------------------------------------------------


def print_timing(retrieval_ms: float, generation_s: float) -> None:
    """
    Print retrieval and generation timings.

    Args:
        retrieval_ms: Retrieval time in milliseconds.
        generation_s: LLM generation time in seconds.
    """
    console.print()
    table = Table(box=box.MINIMAL, show_header=False, expand=False)
    table.add_column("Metric", style="dim")
    table.add_column("Value", style="bold white")
    table.add_row("Retrieval Time", f"{retrieval_ms:.0f} ms")
    table.add_row("Generation Time", f"{generation_s:.2f} s")
    console.print(table)
    console.print(Rule(style="dim"))
    console.print()


# ---------------------------------------------------------------------------
# Error / Warning helpers
# ---------------------------------------------------------------------------


def print_error(message: str) -> None:
    """Print an error message panel."""
    console.print(
        Panel(
            Text(message, style="bold red"),
            title="[bold red]⚠ Error[/]",
            border_style="red",
        )
    )


def print_warning(message: str) -> None:
    """Print a warning message."""
    console.print(f"  [bold yellow]⚠[/]  [yellow]{message}[/]")


def print_no_answer() -> None:
    """Print the standard 'no information found' message."""
    console.print(
        Panel(
            "[italic]I could not find this information in the university knowledge base.[/]",
            border_style="yellow",
            padding=(0, 2),
        )
    )


def print_goodbye() -> None:
    """Print a farewell message when the user exits."""
    console.print()
    console.print(
        Panel(
            "[bold cyan]Thank you for using the Anurag University AI Assistant. Goodbye! 👋[/]",
            border_style="cyan",
            padding=(0, 2),
        )
    )
    console.print()
