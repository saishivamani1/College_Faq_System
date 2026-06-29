# CLAUDE.md — AI Agent Context for College RAG Backend

> **This file is for AI coding assistants (Claude, Gemini, GPT-4, etc.).**
> It provides the full architectural context, conventions, and working rules
> needed to contribute to or extend this codebase without violating its design.

---

## Project Summary

**College RAG** is a terminal-based Retrieval-Augmented Generation (RAG) backend
for the **Anurag University AI Assistant**. It ingests a university knowledge base
(Markdown, PDF, JSON, plain text), indexes it in **ChromaDB**, and answers
student queries using a **Hugging Face LLM** grounded entirely in the retrieved
context.

There is **no frontend, no REST API, no database, no authentication layer.**
Everything runs from the terminal.

---

## Folder Structure (annotated)

```
college-rag/
│
├── app/
│   ├── config/
│   │   └── settings.py          ← ALL env-var config lives here (Pydantic BaseSettings)
│   ├── embeddings/
│   │   └── embedding_model.py   ← SentenceTransformer singleton; thread-safe
│   ├── vectorstore/
│   │   └── chroma_manager.py    ← ChromaDB client; idempotent upsert; cosine search
│   ├── retrieval/
│   │   ├── retriever.py         ← Embeds query → similarity search → RetrievedChunk[]
│   │   └── reranker.py          ← CrossEncoder reranker; scores (query, chunk) pairs
│   ├── llm/
│   │   └── hf_model.py          ← Model-agnostic HF causal-LM; pipeline wrapper
│   ├── prompts/
│   │   └── prompt_template.py   ← ONLY place prompt strings live; no prompts elsewhere
│   ├── rag/
│   │   └── pipeline.py          ← Orchestrates: retrieve → rerank → prompt → generate
│   ├── utils/
│   │   ├── logger.py            ← Rich console + rotating file logger; get_logger()
│   │   └── formatter.py        ← Rich terminal output; print_* helpers
│   └── ingest/
│       └── ingest.py            ← Standalone ingestion script; run directly
│
├── knowledge_base/              ← Drop documents here (.md .txt .pdf .json)
├── vector_db/                   ← ChromaDB persists here (auto-created)
├── logs/                        ← rag.log rotating file (auto-created)
├── tests/                       ← pytest suite
│   ├── conftest.py              ← Session fixtures
│   ├── test_embeddings.py
│   ├── test_retriever.py
│   └── test_pipeline.py
│
├── chat.py                      ← Entry-point; REPL chatbot
├── requirements.txt
├── .env / .env.example
├── pytest.ini
├── README.md
└── CLAUDE.md                    ← You are here
```

---

## Key Architectural Rules

### 1. Singletons everywhere
All heavy objects (embedding model, reranker, LLM, ChromaDB client) follow the
**thread-safe double-checked locking singleton** pattern.  Always use the
`get_*()` factory functions, never instantiate directly in application code:

```python
from app.embeddings.embedding_model import get_embedding_model
from app.vectorstore.chroma_manager import get_chroma_manager
from app.retrieval.reranker import get_reranker
from app.llm.hf_model import get_llm
```

### 2. All config from .env via settings.py
No hardcoded values anywhere. Every configurable parameter lives in
`app/config/settings.py` as a Pydantic `Field`. Read it like:

```python
from app.config.settings import settings

model_name = settings.hf_model
top_k = settings.top_k
```

Never import `os.getenv` or `dotenv` directly in application modules.

### 3. Prompt strings only in prompt_template.py
`app/prompts/prompt_template.py` is the **single source of truth** for all
LLM prompt strings. The pipeline imports `build_prompt()` from there.
Never write raw prompt strings in pipeline.py, hf_model.py, or chat.py.

### 4. RetrievedChunk is the data contract
`app/retrieval/retriever.py::RetrievedChunk` is the shared dataclass passed
between retriever → reranker → pipeline → formatter. Its fields are:

```python
@dataclass
class RetrievedChunk:
    chunk_id: str
    text: str
    score: float
    source: str = ""
    title: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
```

Do not change this interface without updating every consumer.

### 5. RAGResponse is the pipeline output contract
`app/rag/pipeline.py::RAGResponse` is returned by `RAGPipeline.run()` and
consumed by `chat.py`. Its `.sources` property deduplicates citations.

### 6. Ingestion is idempotent
ChromaDB's `upsert` semantics ensure running `ingest.py` multiple times is safe.
Chunk IDs are content-addressed SHA-256 hashes (first 24 hex chars) of
`source + text[:200]`, so the same chunk always maps to the same ID.

### 7. Logging convention
Use `get_logger(__name__)` at module level:

```python
from app.utils.logger import get_logger
log = get_logger(__name__)
```

Never call `print()` directly in application modules — use `log.*` for debug
output and the `formatter.py` helpers for user-visible terminal output.

### 8. Terminal output only through formatter.py
`app/utils/formatter.py` owns the Rich console. Import and call its `print_*()`
helpers in `chat.py`. Do not create additional `Console()` instances.

---

## Pipeline Flow (Step-by-Step)

```
chat.py → RAGPipeline.run(question)
               │
               ├─ 1. Retriever.retrieve(question, top_k=10)
               │       │
               │       ├─ EmbeddingModel.encode_single(question) → query_vec
               │       └─ ChromaManager.similarity_search(query_vec, top_k=10)
               │               → List[RetrievedChunk] (cosine similarity ordered)
               │
               ├─ 2. Reranker.rerank(question, chunks, top_n=5)
               │       → CrossEncoder.predict([(q, text), ...])
               │       → Sorted by reranker score → top 5 chunks
               │
               ├─ 3. build_prompt(question, top_chunks)
               │       → SYSTEM_INSTRUCTION + CONTEXT_BLOCK + QUESTION
               │
               └─ 4. HFModel.generate(prompt)
                       → HF pipeline(text-generation)
                       → (answer: str, generation_s: float)
```

---

## Ingestion Flow

```
python app/ingest/ingest.py
      │
      ├─ _discover_files(kb_root)   → List[Path] (.md .txt .pdf .json)
      ├─ _parse_file(path)          → List[{text, source, title, file}]
      ├─ _make_chunk_id(chunk, idx) → SHA-256[:24] or override
      ├─ EmbeddingModel.encode(texts) → np.ndarray
      └─ ChromaManager.upsert_chunks(ids, embeddings, documents, metadatas)
```

---

## How to Add a New File Type

1. Add the extension to `SUPPORTED_EXTENSIONS` in `ingest.py`.
2. Write a `_parse_<format>(path: Path) -> List[Dict[str, Any]]` function.
3. Dispatch from `_parse_file()`.
4. Each returned dict must have at minimum: `text`, `source`, `title`, `file`.

---

## How to Switch the LLM

Change only the `.env` file:

```env
HF_MODEL=Qwen/Qwen2.5-7B-Instruct
```

The `HFModel` class in `hf_model.py` uses `AutoModelForCausalLM` and
`AutoTokenizer` — fully model-agnostic. Supported families:

| Model | .env value |
|---|---|
| Qwen 2.5 (default) | `Qwen/Qwen2.5-7B-Instruct` |
| Gemma 2 | `google/gemma-2-2b-it` |
| TinyLlama | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` |
| Mistral | `mistralai/Mistral-7B-Instruct-v0.3` |
| Llama 3 | `meta-llama/Meta-Llama-3-8B-Instruct` |

---

## How to Add Metadata Filtering

`Retriever.retrieve()` accepts an optional `metadata_filter` parameter:

```python
chunks, ms = retriever.retrieve(
    "What is the hostel curfew?",
    metadata_filter={"source": "Hostel Rules"},
)
```

This maps directly to ChromaDB's `where` clause.

---

## Testing

```bash
# All tests (requires model download for embedding tests)
pytest

# Fast mocked tests only (no model downloads)
pytest tests/test_pipeline.py tests/test_retriever.py

# With verbose output
pytest -v
```

Test files:

| File | Scope |
|---|---|
| `tests/conftest.py` | Shared fixtures (session-scoped embedding model) |
| `tests/test_embeddings.py` | EmbeddingModel: encode, normalise, singleton |
| `tests/test_retriever.py` | RetrievedChunk dataclass + Retriever with mocks |
| `tests/test_pipeline.py` | RAGPipeline happy-path, refusal, error cases |

---

## Common Gotchas

1. **Empty collection error**: If you see `RuntimeError: The ChromaDB collection is empty`,
   run `python app/ingest/ingest.py` first.

2. **HF Token for gated models**: Llama and some Mistral variants require accepting
   the license on HuggingFace.co and setting `HF_TOKEN` in `.env`.

3. **Windows path separators**: `settings.chroma_db_dir` and
   `settings.knowledge_base_dir` return `pathlib.Path` objects — always use
   them instead of raw strings for cross-platform compatibility.

4. **CPU inference is slow**: Running large models at float32 on CPU
   can take 30–120 seconds per response. Use `DEVICE=cuda` or switch to
   TinyLlama for faster CPU inference.

5. **ChromaDB cosine distance vs similarity**: ChromaDB returns *distance*
   (lower = more similar for cosine). The retriever converts this to
   *similarity* (`score = 1 - distance`) before returning chunks.

6. **Rich markup in log messages**: The logger uses Rich markup (`[bold]…[/]`).
   Do not use angle-bracket HTML tags in log messages as they conflict.

---

## Environment Variable Quick Reference

```env
HF_TOKEN=               # Hugging Face API token
HF_MODEL=               # LLM model ID
EMBEDDING_MODEL=        # Sentence-Transformer model ID
RERANKER_MODEL=         # CrossEncoder model ID
CHROMA_DB_PATH=         # Path to ChromaDB directory
CHROMA_COLLECTION=      # ChromaDB collection name
KNOWLEDGE_BASE_PATH=    # Path to knowledge base root
TOP_K=10                # Chunks to retrieve pre-rerank
FINAL_CONTEXT=5         # Chunks passed to LLM post-rerank
DEVICE=auto             # auto | cpu | cuda | cuda:0 | mps
MAX_NEW_TOKENS=512      # Max LLM output tokens
TEMPERATURE=0.1         # Sampling temperature
LOG_LEVEL=INFO          # DEBUG | INFO | WARNING | ERROR
LOG_DIR=./logs          # Log file directory
```

---

## Do Not

- ❌ Add frontend / API code to this repository.
- ❌ Hardcode model names, paths, or secrets anywhere.
- ❌ Write prompt strings outside `prompt_template.py`.
- ❌ Instantiate models directly — always use `get_*()` factories.
- ❌ Call `print()` in application modules — use `log.*` or `formatter.py`.
- ❌ Store secrets in `.env.example` or `README.md`.
- ❌ Break the `RetrievedChunk` or `RAGResponse` interface without updating all consumers.

---

*Last updated: 2026-06-26*
