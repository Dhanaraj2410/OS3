# L2-01 RAG Chatbot

Document-based Q&A chatbot using LangChain + FAISS + OpenAI.

## Setup
```bash
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # add OPENAI_API_KEY
python main.py ingest       # indexes everything in DOCS_DIR (PDF/TXT/MD)
python main.py chat         # add -v to see snippets + the rewritten query
python main.py ask "How many days of sick leave do I get?"
```

## Architecture
```
 docs (PDF/TXT) -> loaders -> RecursiveCharacterTextSplitter -> OpenAI embeddings -> FAISS (on disk)

 user question + history
      -> [1] query rewrite (LLM): follow-up -> standalone question
      -> [2] FAISS top-k similarity search + relevance-score threshold
      -> [3] numbered context + history -> LLM (grounded prompt) -> answer with [n] citations
      -> [4] append turn to sliding-window memory
```

## Retrieval strategy
| Decision | Choice | Why |
|---|---|---|
| Chunking | 1000 chars, 150 overlap, recursive (paragraph > sentence > word) | Keeps ideas intact; overlap prevents answers being cut at boundaries |
| Embeddings | `text-embedding-3-small` | Cheap, strong baseline; swappable via `.env` |
| Vector store | FAISS (local, persisted) | No server needed; fast for small/medium corpora |
| Retrieval | Top-k (4) + minimum relevance score | Threshold lets the bot say "not found" instead of hallucinating |
| Context-awareness | LLM query rewriting + last 5 turns as memory | Follow-ups like "what about secondary caregivers?" retrieve correctly |
| Grounding | System prompt: answer only from context, cite `[n]` | Reduces hallucination; sources are verifiable |

## Tuning
- Answers missing but docs contain them -> lower `SCORE_THRESHOLD` or raise `TOP_K`.
- Irrelevant answers/noisy sources -> raise `SCORE_THRESHOLD`.
- Long dense docs -> larger `CHUNK_SIZE`; short FAQ-style docs -> smaller.

## Possible extensions (good interview talking points)
MMR for diversity, hybrid BM25 + vector search, cross-encoder re-ranking, metadata filters,
streaming, local LLM/embeddings via Ollama, RAG evaluation (RAGAS), FastAPI/Streamlit front end.

## Example session
Run `python main.py chat -v` on `sample_docs/` and paste your real transcript here
(deliverable: "example queries and outputs"). Suggested queries:
1. How many days of annual leave do I get?
2. How much of it can I carry forward?        (follow-up, tests query rewriting)
3. What is the CEO's favourite colour?         (out-of-scope, should refuse)
