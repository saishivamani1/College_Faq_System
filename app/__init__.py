# college-rag/app/__init__.py
"""
College RAG — Application Package.

Sub-packages:
    config      — Settings and environment variable loading.
    embeddings  — Sentence-Transformer embedding model.
    vectorstore — ChromaDB persistence layer.
    retrieval   — Similarity retriever and cross-encoder reranker.
    llm         — Hugging Face LLM wrapper.
    prompts     — Prompt template construction.
    rag         — Orchestration pipeline.
    utils       — Logger and Rich formatter helpers.
    ingest      — Knowledge-base ingestion pipeline.
"""
