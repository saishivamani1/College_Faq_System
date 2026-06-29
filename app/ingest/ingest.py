"""
ingest.py
---------
Knowledge-base ingestion pipeline for the College RAG system.

Responsibilities:
    - Discover all supported knowledge-base files under ``KNOWLEDGE_BASE_PATH``.
    - Parse each file into text chunks (Markdown, PDF, JSON, plain text).
    - Generate embeddings for each chunk.
    - Upsert into ChromaDB (idempotent — duplicate chunk IDs are skipped).
    - Display progress using Rich.

Supported file types:
    - ``.md``   — Markdown documents
    - ``.txt``  — Plain text / FAQ datasets
    - ``.pdf``  — PDF documents (via pypdf)
    - ``.json`` — JSON documents / chunk metadata

Usage::

    python app/ingest/ingest.py

Or with a custom knowledge-base path::

    KNOWLEDGE_BASE_PATH=/path/to/kb python app/ingest/ingest.py
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Generator, List, Tuple

# Add the project root to sys.path so that ``app.*`` imports resolve when this
# script is executed directly (i.e. ``python app/ingest/ingest.py``).
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.rule import Rule
from rich.table import Table

from app.config.settings import settings
from app.embeddings.embedding_model import get_embedding_model
from app.utils.logger import get_logger
from app.vectorstore.chroma_manager import get_chroma_manager

log = get_logger("ingest")
console = Console()

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CHUNK_BATCH_SIZE = 64           # Chunks per embedding batch
SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf", ".json"}


# ---------------------------------------------------------------------------
# File parsers
# ---------------------------------------------------------------------------


def _parse_markdown(path: Path) -> List[Dict[str, Any]]:
    """
    Parse a Markdown file into chunks split at H1/H2 headers.

    Args:
        path: Path to the ``.md`` file.

    Returns:
        List of dicts with ``text``, ``source``, ``title``, and ``file`` keys.
    """
    text = path.read_text(encoding="utf-8", errors="replace")
    chunks: List[Dict[str, Any]] = []
    current_title = path.stem
    current_lines: List[str] = []

    def _flush() -> None:
        body = "\n".join(current_lines).strip()
        if body:
            chunks.append(
                {
                    "text": body,
                    "source": path.stem,
                    "title": current_title,
                    "file": str(path),
                }
            )

    for line in text.splitlines():
        if line.startswith("# ") or line.startswith("## "):
            _flush()
            current_title = line.lstrip("#").strip()
            current_lines = []
        else:
            current_lines.append(line)

    _flush()
    return chunks


def _parse_text(path: Path) -> List[Dict[str, Any]]:
    """
    Parse a plain-text file into 500-word sliding-window chunks.

    Args:
        path: Path to the ``.txt`` file.

    Returns:
        List of chunk dicts.
    """
    text = path.read_text(encoding="utf-8", errors="replace")
    words = text.split()
    chunk_size, overlap = 500, 50
    chunks: List[Dict[str, Any]] = []
    idx = 0

    while idx < len(words):
        snippet = " ".join(words[idx : idx + chunk_size])
        chunks.append(
            {
                "text": snippet,
                "source": path.stem,
                "title": f"{path.stem} (chunk {len(chunks) + 1})",
                "file": str(path),
            }
        )
        idx += chunk_size - overlap

    return chunks


def _parse_pdf(path: Path) -> List[Dict[str, Any]]:
    """
    Parse a PDF file page-by-page into chunks.

    Requires ``pypdf`` (included in requirements.txt).

    Args:
        path: Path to the ``.pdf`` file.

    Returns:
        List of chunk dicts (one per page).
    """
    try:
        from pypdf import PdfReader  # noqa: PLC0415
    except ImportError:
        log.warning("pypdf not installed — skipping PDF file: %s", path)
        return []

    reader = PdfReader(str(path))
    chunks: List[Dict[str, Any]] = []
    for page_num, page in enumerate(reader.pages, start=1):
        page_text = (page.extract_text() or "").strip()
        if page_text:
            chunks.append(
                {
                    "text": page_text,
                    "source": path.stem,
                    "title": f"Page {page_num}",
                    "file": str(path),
                }
            )
    return chunks


def _parse_json(path: Path) -> List[Dict[str, Any]]:
    """
    Parse a JSON knowledge-base file.

    Handles two formats:
    1. A list of chunk objects with ``text`` (and optionally ``source``,
       ``title``, ``chunk_id``) keys.
    2. A single object with a ``chunks`` list following the same schema.

    Args:
        path: Path to the ``.json`` file.

    Returns:
        List of chunk dicts.
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        log.error("Failed to parse JSON file %s: %s", path, exc)
        return []

    raw_chunks: List[Dict[str, Any]] = []
    if isinstance(data, list):
        raw_chunks = data
    elif isinstance(data, dict) and "chunks" in data:
        raw_chunks = data["chunks"]
    else:
        # Treat the whole dict as a single chunk.
        raw_chunks = [data]

    chunks: List[Dict[str, Any]] = []
    for item in raw_chunks:
        if not isinstance(item, dict):
            continue
        text = item.get("text") or item.get("content") or ""
        if not text:
            continue
        chunks.append(
            {
                "text": str(text),
                "source": item.get("source", path.stem),
                "title": item.get("title", item.get("section", "")),
                "file": str(path),
                # Preserve a pre-existing chunk_id if present.
                "_chunk_id_override": item.get("chunk_id", item.get("id", "")),
            }
        )
    return chunks


# ---------------------------------------------------------------------------
# Chunk ID generation
# ---------------------------------------------------------------------------


def _make_chunk_id(chunk: Dict[str, Any], idx: int) -> str:
    """
    Generate a stable, deterministic chunk ID.

    If the chunk dict contains a pre-computed ``_chunk_id_override`` value
    that is non-empty, use it directly.  Otherwise, hash the source name
    plus the first 200 characters of the text for a content-addressed ID.

    Args:
        chunk: The chunk dictionary.
        idx:   Sequential index within the current file (used as salt if no
               better identifier is available).

    Returns:
        A non-empty string suitable as a ChromaDB document ID.
    """
    override = chunk.get("_chunk_id_override", "")
    if override:
        return str(override)

    fingerprint = f"{chunk.get('source', '')}::{chunk.get('text', '')[:200]}::{idx}"
    return hashlib.sha256(fingerprint.encode()).hexdigest()[:24]


# ---------------------------------------------------------------------------
# File discovery
# ---------------------------------------------------------------------------


def _discover_files(kb_root: Path) -> List[Path]:
    """
    Recursively discover all supported knowledge-base files.

    Args:
        kb_root: Root directory to scan.

    Returns:
        Sorted list of :class:`Path` objects with supported extensions.
    """
    files = sorted(
        p for p in kb_root.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    return files


# ---------------------------------------------------------------------------
# Core ingestion logic
# ---------------------------------------------------------------------------


def _parse_file(path: Path) -> List[Dict[str, Any]]:
    """Dispatch to the appropriate parser based on file extension."""
    ext = path.suffix.lower()
    if ext == ".md":
        return _parse_markdown(path)
    if ext == ".txt":
        return _parse_text(path)
    if ext == ".pdf":
        return _parse_pdf(path)
    if ext == ".json":
        return _parse_json(path)
    return []


def _batch_chunks(
    chunks: List[Dict[str, Any]]
) -> Generator[List[Dict[str, Any]], None, None]:
    """Yield successive batches of ``CHUNK_BATCH_SIZE`` from *chunks*."""
    for i in range(0, len(chunks), CHUNK_BATCH_SIZE):
        yield chunks[i : i + CHUNK_BATCH_SIZE]


def run_ingestion(kb_root: Path) -> None:
    """
    Full ingestion pipeline: discover → parse → embed → upsert.

    Args:
        kb_root: Root directory of the knowledge base.
    """
    console.print()
    console.print(Rule("[bold cyan]Anurag University — Knowledge Base Ingestion[/]", style="cyan"))
    console.print()

    if not kb_root.exists():
        console.print(f"[bold red]Knowledge-base directory not found:[/] {kb_root}")
        sys.exit(1)

    # ---- Discover files -------------------------------------------------- #
    files = _discover_files(kb_root)
    if not files:
        console.print(f"[yellow]No supported files found in:[/] {kb_root}")
        sys.exit(0)

    console.print(f"  Found [bold]{len(files)}[/] file(s) under [cyan]{kb_root}[/]\n")

    # ---- Load models and DB ----------------------------------------------- #
    embedder = get_embedding_model()
    db = get_chroma_manager()

    # ---- Parse all files -------------------------------------------------- #
    all_chunks: List[Dict[str, Any]] = []
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        parse_task = progress.add_task("Parsing files …", total=len(files))
        for path in files:
            try:
                chunks = _parse_file(path)
                all_chunks.extend(chunks)
                progress.advance(parse_task)
                log.debug("Parsed %d chunk(s) from %s", len(chunks), path.name)
            except Exception as exc:  # noqa: BLE001
                log.error("Error parsing %s: %s", path, exc)
                progress.advance(parse_task)

    console.print(f"\n  Parsed [bold]{len(all_chunks)}[/] chunk(s) from {len(files)} file(s).")

    if not all_chunks:
        console.print("[yellow]No chunks to ingest.[/]")
        return

    # ---- Assign chunk IDs ------------------------------------------------- #
    for idx, chunk in enumerate(all_chunks):
        chunk["_id"] = _make_chunk_id(chunk, idx)

    # ---- Embed and upsert in batches -------------------------------------- #
    skipped = 0
    upserted = 0
    total_batches = (len(all_chunks) + CHUNK_BATCH_SIZE - 1) // CHUNK_BATCH_SIZE

    t0 = time.perf_counter()
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        embed_task = progress.add_task("Embedding & indexing …", total=len(all_chunks))

        for batch in _batch_chunks(all_chunks):
            texts = [c["text"] for c in batch]
            ids = [c["_id"] for c in batch]

            embeddings = embedder.encode(texts, show_progress=False).tolist()

            metadatas = [
                {
                    "source": c.get("source", ""),
                    "title": c.get("title", ""),
                    "file": c.get("file", ""),
                    "chunk_id": c["_id"],
                }
                for c in batch
            ]

            db.upsert_chunks(
                ids=ids,
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas,
            )

            upserted += len(batch)
            progress.advance(embed_task, len(batch))

    elapsed = time.perf_counter() - t0

    # ---- Summary ---------------------------------------------------------- #
    console.print()
    table = Table(show_header=False, box=None)
    table.add_column("Metric", style="dim")
    table.add_column("Value", style="bold white")
    table.add_row("Total chunks indexed", str(upserted))
    table.add_row("Collection size", str(db.count()))
    table.add_row("Total time", f"{elapsed:.2f} s")
    console.print(table)
    console.print()
    console.print(Rule("[bold green]Ingestion complete[/]", style="green"))
    console.print()


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_ingestion(kb_root=settings.knowledge_base_dir)
