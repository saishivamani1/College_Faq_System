"""
conftest.py
-----------
Shared pytest fixtures for the College RAG test suite.
"""

from __future__ import annotations

import pytest


@pytest.fixture(scope="session")
def embedding_model():
    """
    Return a real EmbeddingModel instance loaded once per test session.

    This fixture will download the model on first run.
    Skip tests that use this fixture with ``pytest -m "not slow"``
    if you want to run only fast, mocked tests.
    """
    from app.embeddings.embedding_model import get_embedding_model

    return get_embedding_model()
