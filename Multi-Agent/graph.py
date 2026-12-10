"""LangGraph RAG workflow: document retrieval + grading + self-correction + long-term vector memory.

START -> rewrite_query -> recall_memory -> retrieve_docs -> grade_docs
            grade_docs --(relevant chunks)--------------> generate ----+
            grade_docs --(none, retries left)--> transform_query -> retrieve_docs  (loop)
            grade_docs --(none, retries exhausted)-----> fallback -----+
                                                        update_memory <-+ -> END
"""
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from config import Settings, settings
from core.embeddings import LocalEmbeddings, similarity_search_with_relevance_scores
from core.llm import GeminiClient
from ingest import load_document_index

NO_ANSWER = "I couldn't find anything relevant to that in the documents or in our earlier conversations."


# ---------------------------------------------------------------- state schema
class GraphState(TypedDict, total=False):
    question: str                                   # raw user input
    user_id: str                                    # scopes long-term memory
    messages: Annotated[list[BaseMessage], add_messages]  # short-term chat history (checkpointed per thread)
    search_query: str                               # query currently used for retrieval
    tried_queries: list[str]                        # [0] is the standalone question; rest are retries
    memories: list[str]                             # recalled long-term memories
    candidates: list[dict]                          # retrieved chunks before grading
    relevant: list[dict]                            # chunks that passed grading
    retries: int                                    # re-retrieval loops used so far
    answer: str
    grounded: bool                                  # True only if answer used relevant document chunks
    trace: list[str]                                # human-readable execution trace for this turn


class Grade(BaseModel):
    relevant: bool = Field(description="True if the passage contains information useful for answering the question")


def _fmt_docs(chunks: list[dict]) -> str:
    if not chunks:
        return "(no relevant document passages were found)"
    out = []
    for i, c in enumerate(chunks, 1):
        page = f", page {c['page']}" if c.get("page") else ""
        out.append(f"[{i}] ({c['source']}{page})\n{c['content']}")
    return "\n\n".join(out)


def _fmt_history(history: list[BaseMessage]) -> str:
    return "\n".join(f"{message.type}: {message.content}" for message in history)


# ----------------------------------------------------------------------- graph
class RAGGraph:
    def __init__(self, cfg: Settings = settings):
        cfg.validate_embeddings()
        self.cfg = cfg
        self.docs = load_document_index(cfg)
        emb = LocalEmbeddings(cfg.embedding_model)
        self.memory = _memory(emb, cfg)

        self._llm: GeminiClient | None = None
        self.graph = self._build()

    @property
    def llm(self) -> GeminiClient:
        if self._llm is None:
            self._llm = GeminiClient(self.cfg)
        return self._llm

    # ---- nodes: each returns only the state keys it changes -------------
    def rewrite_query(self, state: GraphState) -> dict:
        history = state.get("messages", [])[-2 * self.cfg.max_history_turns:]
        q = state["question"]
        standalone = q
        if history:
            standalone = self.llm.generate_text(
                f"Chat history:\n{_fmt_history(history)}\n\nLatest question:\n{q}",
                system_instruction=(
                    "Rewrite the latest question as a standalone search query, resolving "
                    "references using chat history. Do not answer it. Return only the query."
                ),
                temperature=0,
            )
        return {"search_query": standalone, "tried_queries": [standalone], "retries": 0,
                "trace": [f"rewrite_query  -> '{standalone}'"]}

    def recall_memory(self, state: GraphState) -> dict:
        mems = self.memory.recall(state["search_query"], state.get("user_id", "default"))
        return {"memories": mems, "trace": state["trace"] + [f"recall_memory  -> {len(mems)} long-term memory hit(s)"]}

    def retrieve_docs(self, state: GraphState) -> dict:
        q = state["search_query"]
        hits = similarity_search_with_relevance_scores(self.docs, q, k=self.cfg.top_k)
        cands = [{"content": d.page_content, "source": d.metadata.get("source", "unknown"),
                  "page": d.metadata["page"] + 1 if isinstance(d.metadata.get("page"), int) else None,
                  "score": round(float(s), 3)}
                 for d, s in hits if s >= self.cfg.min_score]
        best = cands[0]["score"] if cands else "n/a"
        return {"candidates": cands,
                "trace": state["trace"] + [f"retrieve_docs  attempt {state['retries'] + 1}: '{q}' -> "
                                           f"{len(cands)} candidate(s), top score {best}"]}

    def grade_docs(self, state: GraphState) -> dict:
        cands, standalone = state["candidates"], state["tried_queries"][0]
        if cands:
            grades = [
                self.llm.generate_structured(
                    f"Question: {standalone}\n\nPassage:\n{c['content']}",
                    Grade,
                    system_instruction=(
                        "Judge whether this passage contains facts useful for answering the "
                        "question. Be strict about topic match."
                    ),
                    temperature=0,
                )
                for c in cands
            ]
            kept = [c for c, g in zip(cands, grades) if g.relevant]
        else:
            kept = []
        # Re-rank: LLM-approved chunks ordered by vector similarity, truncated to the best few
        kept = sorted(kept, key=lambda c: c["score"], reverse=True)[: self.cfg.rerank_keep]
        return {"relevant": kept,
                "trace": state["trace"] + [f"grade_docs     -> {len(kept)}/{len(cands)} chunk(s) judged relevant"]}

    def transform_query(self, state: GraphState) -> dict:
        tried = state["tried_queries"]
        new_q = self.llm.generate_text(
            f"Question: {tried[0]}\nFailed queries: {'; '.join(tried)}",
            system_instruction=(
                "A document search returned no relevant passages. Write one new search query "
                "using synonyms and alternate terminology. Avoid failed queries. Output only "
                "the query."
            ),
            temperature=0,
        ).strip().strip('"')
        return {"search_query": new_q, "tried_queries": tried + [new_q], "retries": state["retries"] + 1,
                "trace": state["trace"] + [f"transform_query -> retry {state['retries'] + 1}/{self.cfg.max_retries}: '{new_q}'"]}

    def generate(self, state: GraphState) -> dict:
        answer = self._answer(state, state["relevant"])
        return {"answer": answer, "grounded": True,
                "trace": state["trace"] + [f"generate       -> answered from {len(state['relevant'])} document chunk(s)"]}

    def fallback(self, state: GraphState) -> dict:
        """Answer general questions with Gemini when RAG finds no relevant documents.

        Retrieved documents remain the only source for company-specific facts.
        Long-term memory may help resolve conversational references, but must
        not be treated as verified policy or factual evidence.
        """
        history = state.get("messages", [])[-2 * self.cfg.max_history_turns:]
        memories = state.get("memories") or []

        answer = self.llm.generate_text(
            f"Recent conversation:\\n{_fmt_history(history) or '(none)'}\\n\\n"
            f"Relevant saved memories (for continuity only):\\n"
            f"{chr(10).join(f'- {m}' for m in memories) or '(none)'}\\n\\n"
            f"User question:\\n{state['question']}\\n\\n"
            "No relevant document passages were found in the knowledge base.",
            system_instruction=(
                "You are a helpful general-purpose assistant. Answer general "
                "educational, programming, and everyday knowledge questions using "
                "your general knowledge. Do not claim that your answer came from "
                "the documents. Use saved memories only to understand references "
                "and conversation context, not as proof of company policies or "
                "other factual claims. If the question asks for private, company-specific, "
                "or document-specific information that is not present in the supplied "
                "memory, clearly say that you cannot verify it. Be accurate and concise."
            ),
            temperature=0,
            max_output_tokens=4096,
        )

        note = "answered using Gemini general knowledge (no relevant RAG documents)"
        return {
            "answer": answer,
            "grounded": False,
            "relevant": [],
            "trace": state["trace"] + [f"fallback       -> {note}"],
        }

    def update_memory(self, state: GraphState, config: RunnableConfig) -> dict:
        """Memory WRITE POLICY: store a one-sentence summary only for grounded, non-trivial, non-duplicate turns."""
        q, a = state["question"], state["answer"]
        if not state["grounded"]:
            decision = "discarded (answer not grounded in documents)"
        elif len(q.strip()) < 15:
            decision = "discarded (trivial turn)"
        else:
            summary = self.llm.generate_text(
                f"User: {q}\nAssistant: {a}",
                system_instruction=(
                    "Condense this exchange into one self-contained sentence a future assistant "
                    "could use as a memory. Include what the user asked and the key fact answered. "
                    "Avoid pronouns such as 'it' or 'that'."
                ),
                temperature=0,
            )
            thread_id = config.get("configurable", {}).get("thread_id", "default")
            stored = self.memory.remember(summary, state.get("user_id", "default"), thread_id)
            decision = f"stored: {summary}" if stored else "skipped (near-duplicate memory)"
        return {"messages": [HumanMessage(q), AIMessage(a)],
                "trace": state["trace"] + [f"update_memory  -> {decision}"]}

    # ---- helpers / routing ----------------------------------------------
    def _answer(self, state: GraphState, chunks: list[dict]) -> str:
        mems = state.get("memories") or []
        history = state.get("messages", [])[-2 * self.cfg.max_history_turns:]
        return self.llm.generate_text(
            f"Chat history:\n{_fmt_history(history) or '(none)'}\n\n"
            f"Question:\n{state['question']}\n\n"
            f"Document context:\n{_fmt_docs(chunks)}\n\n"
            f"Memory:\n{chr(10).join(f'- {m}' for m in mems) or '(none)'}",
            system_instruction=(
                "Answer using DOCUMENT CONTEXT as the source of facts and cite passages like "
                "[1], [2]. MEMORY is only for personalization or resolving references, never "
                "document facts. If the context does not answer the question, say you could not "
                "find it. Do not guess. Be concise."
            ),
            temperature=0,
            max_output_tokens=4096,
        )

    def route_after_grading(self, state: GraphState) -> str:
        if state["relevant"]:
            return "generate"
        if state["retries"] < self.cfg.max_retries:   # loop is bounded: at most max_retries re-retrievals
            return "transform_query"
        return "fallback"

    def _build(self):
        g = StateGraph(GraphState)
        for name in ["rewrite_query", "recall_memory", "retrieve_docs", "grade_docs",
                     "transform_query", "generate", "fallback", "update_memory"]:
            g.add_node(name, getattr(self, name))
        g.add_edge(START, "rewrite_query")
        g.add_edge("rewrite_query", "recall_memory")
        g.add_edge("recall_memory", "retrieve_docs")
        g.add_edge("retrieve_docs", "grade_docs")
        g.add_conditional_edges("grade_docs", self.route_after_grading,
                                {"generate": "generate", "transform_query": "transform_query", "fallback": "fallback"})
        g.add_edge("transform_query", "retrieve_docs")   # the self-correction loop
        g.add_edge("generate", "update_memory")
        g.add_edge("fallback", "update_memory")
        g.add_edge("update_memory", END)
        # MemorySaver = per-thread short-term state. Swap for SqliteSaver/PostgresSaver to resume across restarts.
        return g.compile(checkpointer=MemorySaver())

    # ---- public API ------------------------------------------------------
    def run(self, question: str, user_id: str = "default", thread_id: str = "default", on_step=None) -> dict:
        if not question.strip():
            raise ValueError("Question must not be empty.")
        self.cfg.validate_llm()
        config = {"configurable": {"thread_id": thread_id}}
        for update in self.graph.stream({"question": question.strip(), "user_id": user_id},
                                        config, stream_mode="updates"):
            for node, out in update.items():
                if on_step and out and out.get("trace"):
                    on_step(node, out["trace"][-1])
        return self.graph.get_state(config).values


def _memory(emb, cfg):
    from memory import VectorMemory
    return VectorMemory(emb, cfg)
