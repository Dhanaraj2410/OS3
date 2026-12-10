# Gemini Multi-Agent RAG

A Python application combining a LangGraph retrieval workflow, FAISS document and
long-term-memory indexes, and a four-agent Gemini workflow. Gemini handles every
LLM call through the shared `core/llm.py` integration. Sentence Transformers
creates embeddings locally; no OpenAI API or embedding calls are used.

## Architecture

### Multi-agent workflow

`python main.py workflow "Research Artificial Intelligence and create a beginner-friendly learning roadmap."`

The coordinator delegates work to four distinct agents:

1. **Planner Agent** turns the request into ordered subtasks and a focused search query.
2. **Research Agent** retrieves and reranks evidence from the local FAISS document index, then summarizes findings.
3. **Executor Agent** prepares the requested deliverable from the plan and findings.
4. **Reviewer Agent** checks the draft and can request one correction pass.

The CLI displays each delegation and its execution trace. Research can use general
background knowledge when the indexed documents do not contain relevant material;
it identifies that distinction in its findings.

### RAG and memory workflow

`main.py ask` and `main.py chat` retain the LangGraph workflow:

```mermaid
flowchart TD
    S([START]) --> A[rewrite_query]
    A --> B[recall_memory]
    B --> C[retrieve_docs]
    C --> D[grade_docs]
    D -->|relevant chunks| G[generate]
    D -->|none, retries left| T[transform_query]
    T --> C
    D -->|retries exhausted| F[fallback]
    G --> M[update_memory]
    F --> M
    M --> E([END])
```

It preserves query rewriting, relevance grading, similarity-based reranking,
bounded retrieval retries, short-term conversation history, and per-user
long-term vector memory. Only document-grounded, non-trivial responses are saved
to long-term memory.

## Windows PowerShell setup

From the project directory:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

If `.env` already exists, do not overwrite it. Add or update the settings below
while preserving existing values, and provide a valid Gemini API key:

```dotenv
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_gemini_api_key
CHAT_MODEL=gemini-2.5-flash

EMBEDDING_PROVIDER=local
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2

DOCS_DIR=.
INDEX_DIR=faiss_index
MEMORY_DIR=memory_index

CHUNK_SIZE=1000
CHUNK_OVERLAP=150
TOP_K=6
MIN_SCORE=0.10
RERANK_KEEP=3

MAX_RETRIES=2
GEMINI_MAX_RETRIES=5
GEMINI_TIMEOUT_SECONDS=30
MAX_HISTORY_TURNS=5
MEMORY_TOP_K=3
MEMORY_THRESHOLD=0.30
MEMORY_DUPLICATE_THRESHOLD=0.95
```

Get an API key from Google AI Studio. `sentence-transformers/all-MiniLM-L6-v2`
is downloaded on first embedding use and then runs locally. Model download
requires network access the first time.

## FAISS indexing

Build or rebuild the document index from supported PDF, TXT, and Markdown files
directly inside `DOCS_DIR`:

```powershell
python main.py ingest
```

The existing chunk size and overlap are retained. The app writes the model name and vector dimension alongside each FAISS index.
If a document index was built with another embedding model or predates the
metadata, it is archived and rebuilt from `DOCS_DIR` on next use. An
incompatible memory index is moved to a sibling `*.incompatible-N` directory
to preserve its files; new memories use the configured local model.

## CLI

```powershell
python main.py -h
python main.py ingest
python main.py chat -v
python main.py ask "Explain the Multi-Agent System"
python main.py workflow "Research Artificial Intelligence and create a beginner-friendly learning roadmap."
python main.py diagram
```

`chat` supports `--user` and `--thread` to scope memory and history. Add `-v` or
`--verbose` to `ask` or `chat` to show the RAG node trace. `workflow` always
prints agent execution logs and retrieved source details.

## Troubleshooting

- **Missing/invalid Gemini key:** set `GEMINI_API_KEY` in `.env`. The existing
  `.env` is not rewritten automatically. Invalid-key and API errors are shown
  as failures; check that the key is active and has API access.
- **Quota or network errors:** Gemini requests use up to five exponential
  backoff retries with jitter. `GEMINI_TIMEOUT_SECONDS` configures the request
  timeout; `MAX_RETRIES` continues to control only RAG retrieval retries.
  Temporary HTTP 429 responses respect `Retry-After` when provided; exhausted
  daily/API quotas stop immediately and prompt you to check usage limits or
  billing. Other persistent rate limits or service outages produce a
  user-friendly temporary unavailability message. Invalid-key and permission
  errors are not retried.
- **Empty or invalid structured response:** the shared client reports a clear
  generation error instead of returning an empty result.
- **Missing document index:** run `python main.py ingest` before `ask`, `chat`,
  `workflow`, or `diagram`.
- **FAISS model/dimension mismatch:** the document index is archived and
  rebuilt automatically from source files. The memory index is also archived,
  preserving its data while new memories use the configured model.
- **Embedding model download/load errors:** confirm network access for the
  initial download and sufficient local disk space. Embedding and FAISS errors
  are surfaced to the caller.
- **No relevant documents:** add relevant PDF, TXT, or Markdown documents to
  `DOCS_DIR`; the RAG commands avoid guessing when no evidence is found.
