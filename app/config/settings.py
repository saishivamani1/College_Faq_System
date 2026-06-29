"""
settings.py
-----------
Centralized configuration management for the College RAG system.
All values are loaded from environment variables via python-dotenv.
Never hardcode any configuration values here.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings

# Load .env file from the project root (two levels up from this file)
_ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(dotenv_path=_ENV_FILE, override=False)


class Settings(BaseSettings):
    """
    Application-wide settings loaded from environment variables.

    All fields are read from the .env file located at the project root.
    Defaults are provided where sensible, but sensitive fields (e.g.
    HF_TOKEN) must be set explicitly.
    """

    # ------------------------------------------------------------------ #
    # Hugging Face                                                          #
    # ------------------------------------------------------------------ #
    hf_token: str = Field(
        default="",
        alias="HF_TOKEN",
        description="Hugging Face API token for gated model access.",
    )

    hf_model: str = Field(
        default="Qwen/Qwen2.5-72B-Instruct",
        alias="HF_MODEL",
        description=(
            "Hugging Face model ID for text generation. "
            "Replaceable with Qwen2.5, Gemma, TinyLlama, Mistral, Llama, etc."
        ),
    )

    # ------------------------------------------------------------------ #
    # Embedding                                                             #
    # ------------------------------------------------------------------ #
    embedding_model: str = Field(
        default="BAAI/bge-large-en-v1.5",
        alias="EMBEDDING_MODEL",
        description="Sentence-Transformers model ID for embedding generation.",
    )

    # ------------------------------------------------------------------ #
    # Reranker                                                              #
    # ------------------------------------------------------------------ #
    reranker_model: str = Field(
        default="BAAI/bge-reranker-large",
        alias="RERANKER_MODEL",
        description="Cross-encoder model ID used for reranking retrieved chunks.",
    )

    # ------------------------------------------------------------------ #
    # Vector Store                                                          #
    # ------------------------------------------------------------------ #
    chroma_db_path: str = Field(
        default="./vector_db",
        alias="CHROMA_DB_PATH",
        description="Local filesystem path where ChromaDB persists its data.",
    )

    chroma_collection_name: str = Field(
        default="college_rag",
        alias="CHROMA_COLLECTION",
        description="Name of the ChromaDB collection that holds document chunks.",
    )

    # ------------------------------------------------------------------ #
    # Knowledge Base                                                        #
    # ------------------------------------------------------------------ #
    knowledge_base_path: str = Field(
        default="./knowledge_base",
        alias="KNOWLEDGE_BASE_PATH",
        description="Root directory containing all knowledge-base source files.",
    )

    # ------------------------------------------------------------------ #
    # Retrieval Parameters                                                  #
    # ------------------------------------------------------------------ #
    top_k: int = Field(
        default=10,
        alias="TOP_K",
        description="Number of chunks to retrieve from ChromaDB before reranking.",
        ge=1,
        le=100,
    )

    final_context: int = Field(
        default=5,
        alias="FINAL_CONTEXT",
        description="Number of top-ranked chunks to pass to the LLM as context.",
        ge=1,
        le=20,
    )

    # ------------------------------------------------------------------ #
    # Device                                                                #
    # ------------------------------------------------------------------ #
    device: str = Field(
        default="auto",
        alias="DEVICE",
        description=(
            "Compute device to use. 'auto' selects CUDA if available, else CPU. "
            "Explicit values: 'cpu', 'cuda', 'cuda:0', 'mps'."
        ),
    )

    # ------------------------------------------------------------------ #
    # Logging                                                               #
    # ------------------------------------------------------------------ #
    log_level: str = Field(
        default="INFO",
        alias="LOG_LEVEL",
        description="Python logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL).",
    )

    log_dir: str = Field(
        default="./logs",
        alias="LOG_DIR",
        description="Directory where rotating log files are stored.",
    )

    # ------------------------------------------------------------------ #
    # Generation                                                            #
    # ------------------------------------------------------------------ #
    max_new_tokens: int = Field(
        default=512,
        alias="MAX_NEW_TOKENS",
        description="Maximum number of tokens to generate per LLM response.",
        ge=64,
        le=4096,
    )

    temperature: float = Field(
        default=0.1,
        alias="TEMPERATURE",
        description="Sampling temperature for LLM generation (lower = more deterministic).",
        ge=0.0,
        le=2.0,
    )

    # ------------------------------------------------------------------ #
    # Validators                                                            #
    # ------------------------------------------------------------------ #
    @field_validator("device")
    @classmethod
    def _resolve_device(cls, v: str) -> str:
        """Resolve 'auto' to the best available device at runtime."""
        if v.lower() == "auto":
            try:
                import torch  # noqa: PLC0415

                return "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                return "cpu"
        return v.lower()

    model_config = {
        "populate_by_name": True,
        "extra": "ignore",
    }

    # ------------------------------------------------------------------ #
    # Convenience Properties                                                #
    # ------------------------------------------------------------------ #
    @property
    def chroma_db_dir(self) -> Path:
        """Resolved absolute path to the ChromaDB directory."""
        return Path(self.chroma_db_path).resolve()

    @property
    def knowledge_base_dir(self) -> Path:
        """Resolved absolute path to the knowledge-base root directory."""
        return Path(self.knowledge_base_path).resolve()

    @property
    def log_dir_path(self) -> Path:
        """Resolved absolute path to the logs directory."""
        return Path(self.log_dir).resolve()


# ---------------------------------------------------------------------------
# Module-level singleton — import this everywhere
# ---------------------------------------------------------------------------
settings: Settings = Settings()
