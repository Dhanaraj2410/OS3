# L2-01 RAG Chatbot

Document-based Q&A chatbot using LangChain + FAISS + Google Gemini.

## Setup
```bash
python -m venv venv
venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
# Edit .env and set GEMINI_API_KEY
python main.py ingest
python main.py chat
python main.py ask "How many days of sick leave do I get?"
```

## Architecture
```
 docs (PDF/TXT) -> loaders -> RecursiveCharacterTextSplitter -> Gemini embeddings -> FAISS (on disk)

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
| Embeddings | `gemini-embedding-001` | Gemini embedding model; swappable via `.env` |
| Vector store | FAISS (local, persisted) | No server needed; fast for small/medium corpora |
| Retrieval | Top-k (4) + minimum relevance score | Threshold lets the bot say "not found" instead of hallucinating |
| Context-awareness | LLM query rewriting + last 5 turns as memory | Follow-ups like "what about secondary caregivers?" retrieve correctly |
| Grounding | System prompt: answer only from context, cite `[n]` | Reduces hallucination; sources are verifiable |

## Tuning
- Answers missing but docs contain them -> lower `SCORE_THRESHOLD` or raise `TOP_K`.
- Irrelevant answers/noisy sources -> raise `SCORE_THRESHOLD`.
- Long dense docs -> larger `CHUNK_SIZE`; short FAQ-style docs -> smaller.

## Gemini configuration
The `.env` file uses:

```text
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-2.5-flash
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
```

The Gemini API key is read only from the environment. Never commit `.env` or place a key
directly in Python source.

The FAISS index is provider-specific. After switching providers, run `python main.py ingest`
again so the index is rebuilt with Gemini embeddings.

## Testing
1. Run `python -c "from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings; print('Gemini imports OK')"` to verify imports.
2. Run `python main.py ingest` and confirm the chunk count and `faiss_index` files are created.
3. Run `python main.py ask "How many days of annual leave do I get?"` and verify the answer is grounded in `sample_docs`.
4. Run `python main.py ask "How much of it can I carry forward?"` as a one-shot question; the answer may require context and should be tested in interactive chat.
5. Run `python main.py chat -v`, ask follow-up questions, use `/reset`, then `/exit`.
6. Verify source citations such as `[1]` and the source list shown by the CLI.

## Possible extensions (good interview talking points)
MMR for diversity, hybrid BM25 + vector search, cross-encoder re-ranking, metadata filters,
streaming, local LLM/embeddings via Ollama, RAG evaluation (RAGAS), FastAPI/Streamlit front end.

## Example session
Run `python main.py chat -v` on `sample_docs/` and paste your real transcript here
(deliverable: "example queries and outputs"). Suggested queries:
1. How many days of annual leave do I get?
2. How much of it can I carry forward?        (follow-up, tests query rewriting)
3. What is the CEO's favourite colour?         (out-of-scope, should refuse)
