"""
logger.py
---------
Structured logging configuration for the College RAG system.

Provides:
    - A rotating file handler that writes to logs/rag.log
    - A Rich-powered console handler for coloured terminal output
    - A module-level ``get_logger`` factory used by every other module
    - Automatic log-directory creation at import time
"""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

from rich.logging import RichHandler

# ---------------------------------------------------------------------------
# Internal bootstrap — avoid circular imports by *not* importing settings here.
# We read the log path and level from the environment directly.
# ---------------------------------------------------------------------------
import os

_LOG_DIR = Path(os.getenv("LOG_DIR", "./logs")).resolve()
_LOG_LEVEL_STR = os.getenv("LOG_LEVEL", "INFO").upper()
_LOG_LEVEL = getattr(logging, _LOG_LEVEL_STR, logging.INFO)
_LOG_FILE = _LOG_DIR / "rag.log"
_MAX_BYTES = 10 * 1024 * 1024  # 10 MB per log file
_BACKUP_COUNT = 5


def _bootstrap_log_dir() -> None:
    """Ensure the log directory exists before we attach handlers."""
    _LOG_DIR.mkdir(parents=True, exist_ok=True)


_bootstrap_log_dir()

# ---------------------------------------------------------------------------
# Module-level root logger for the RAG package.
# All child loggers created via ``get_logger`` inherit these handlers.
# ---------------------------------------------------------------------------
_RAG_ROOT = "college_rag"
_root_logger = logging.getLogger(_RAG_ROOT)

if not _root_logger.handlers:
    _root_logger.setLevel(_LOG_LEVEL)

    # ---- Rich console handler --------------------------------------------------
    _console_handler = RichHandler(
        level=_LOG_LEVEL,
        rich_tracebacks=True,
        tracebacks_show_locals=True,
        show_path=False,
        markup=True,
    )
    _console_handler.setFormatter(logging.Formatter("%(message)s", datefmt="[%X]"))
    _root_logger.addHandler(_console_handler)

    # ---- Rotating file handler -------------------------------------------------
    _file_handler = RotatingFileHandler(
        filename=_LOG_FILE,
        maxBytes=_MAX_BYTES,
        backupCount=_BACKUP_COUNT,
        encoding="utf-8",
    )
    _file_handler.setLevel(_LOG_LEVEL)
    _file_handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    _root_logger.addHandler(_file_handler)

    # Prevent log records from propagating to the root Python logger,
    # which would cause duplicate output in some environments.
    _root_logger.propagate = False


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def get_logger(name: str) -> logging.Logger:
    """
    Return a child logger namespaced under the ``college_rag`` root.

    Args:
        name: Short module/class name, e.g. ``"embeddings"``, ``"retriever"``.

    Returns:
        A :class:`logging.Logger` instance that inherits handlers from the
        root RAG logger and writes both to the console and the rotating file.

    Example::

        from app.utils.logger import get_logger

        log = get_logger(__name__)
        log.info("Embedding model loaded in %.2f s", elapsed)
    """
    return logging.getLogger(f"{_RAG_ROOT}.{name}")


def set_log_level(level: str) -> None:
    """
    Dynamically change the effective log level for all RAG loggers.

    Args:
        level: One of ``"DEBUG"``, ``"INFO"``, ``"WARNING"``, ``"ERROR"``,
               ``"CRITICAL"`` (case-insensitive).
    """
    numeric = getattr(logging, level.upper(), None)
    if numeric is None:
        raise ValueError(f"Invalid log level: {level!r}")
    _root_logger.setLevel(numeric)
    for handler in _root_logger.handlers:
        handler.setLevel(numeric)
