# L3-06 RAG Pipeline with Vector Memory and LangGraph

LangGraph workflow that combines **document retrieval** (FAISS) with **long-term conversational vector memory**
(second FAISS index), with **LLM relevance grading** and a **self-correcting re-retrieval loop**.
Ingestion (`ingest.py`) is reused from the L2-01 chatbot.

## Setup
```bash
pip install -r requirements.txt
cp .env.example .env            # add OPENAI_API_KEY
python main.py ingest           # index the bundled policy files (or DOCS_DIR)
python main.py chat -v          # -v prints the node-by-node trace
python main.py diagram          # Mermaid graph generated from the compiled graph
```

## Graph architecture
```mermaid
flowchart TD
    S([START]) --> A[rewrite_query]
    A --> B[recall_memory]
    B --> C[retrieve_docs]
    C --> D[grade_docs]
    D -->|relevant chunks| G[generate]
    D -->|none, retries left| T[transform_query]
    T --> C
    D -->|none, retries exhausted| F[fallback]
    G --> M[update_memory]
    F --> M
    M --> E([END])
```

## State schema (`GraphState`)
| Key | Purpose |
|---|---|
| `question`, `user_id` | Input; `user_id` scopes long-term memory |
| `messages` | Short-term chat history (`add_messages` reducer), checkpointed per `thread_id` |
| `search_query`, `tried_queries`, `retries` | Retrieval/correction loop control |
| `memories` | Long-term memories recalled for this turn |
| `candidates`, `relevant` | Chunks before / after grading |
| `answer`, `grounded` | Output; `grounded` drives the memory write policy |
| `trace` | Human-readable per-turn execution trace |

## Retrieval and self-correction strategy
1. **Query rewrite** turns follow-ups into standalone queries using short-term history.
2. **Retrieve** top-k (6) chunks by vector similarity; a low `MIN_SCORE` pre-filter drops obvious noise.
3. **Grade**: an LLM (structured output `Grade{relevant: bool}`) judges each chunk against the question. Similarity score alone is
   unreliable (related-sounding text can score high), so the LLM is the relevance gate.
4. **Re-rank**: approved chunks are ordered by similarity and truncated to `RERANK_KEEP` (3).
5. **Self-correction**: if *no* chunk passes, `transform_query` asks the LLM for a different query (synonyms, policy
   terminology, avoiding already-failed queries) and loops back to retrieve.
   **Termination:** at most `MAX_RETRIES` (2) loops, i.e. 3 retrieval attempts. Then `fallback` answers from memory only,
   or admits the answer was not found. It never hallucinates from empty context.

## Memory design
| | Short-term | Long-term (vector) |
|---|---|---|
| Storage | LangGraph checkpointer (`MemorySaver`, keyed by `thread_id`) | FAISS index on disk, metadata `user_id`, `thread_id`, timestamp |
| Scope | Current session | Across sessions, per user |
| Used for | Resolving "it/that", conversational flow | Recalling facts from past sessions beyond the context window |
| Retrieval | Last N turns verbatim | Semantic top-k above `MEMORY_THRESHOLD` |

**Write policy** (`update_memory`): store only turns that were *grounded in documents* and non-trivial (>= 15 chars),
as a **one-sentence LLM summary** (not raw transcript) so recall is dense and cheap. Discard ungrounded/fallback turns
(avoids memorising "I don't know" or hallucinations) and skip near-duplicates (similarity >= 0.95).

**Trade-offs vs buffer/summary memory:** buffer is exact but bounded by the context window; rolling summary is compact but
lossy and not selectively retrievable; vector memory scales indefinitely and retrieves only what is relevant, at the cost of
an embedding call per turn, possible missed recall (threshold tuning), and no guaranteed ordering.

## Example queries (try these, then paste your real `-v` output below)
1. `How many days of sick leave do I get?` -> straight hit, one retrieval attempt.
2. `Can I work from home?` -> vague term; first query may miss, loop rewrites to "remote work / telecommuting / VPN" and succeeds.
3. In a **new** session (`--user` same, new thread): `What did I ask about earlier?` -> answered via long-term memory.
4. `What is the CEO's favourite colour?` -> all retries fail -> fallback "not found"; nothing written to memory.

Expected trace shape for query 2:
```
  · rewrite_query  -> 'Can I work from home?'
  · recall_memory  -> 0 long-term memory hit(s)
  · retrieve_docs  attempt 1: ... -> N candidate(s), top score ...
  · grade_docs     -> k/N chunk(s) judged relevant
  · (if 0) transform_query -> retry 1/2: '<rewritten query>'
  · generate       -> answered from k document chunk(s)
  · update_memory  -> stored: <one-sentence summary>
```
(Shape only; actual numbers depend on your run.)
