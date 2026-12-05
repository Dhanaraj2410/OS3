"""LangGraph RAG workflow: document retrieval + grading + self-correction + long-term vector memory.

START -> rewrite_query -> recall_memory -> retrieve_docs -> grade_docs
            grade_docs --(relevant chunks)--------------> generate ----+
            grade_docs --(none, retries left)--> transform_query -> retrieve_docs  (loop)
            grade_docs --(none, retries exhausted)-----> fallback -----+
                                                        update_memory <-+ -> END
"""
from pathlib import Path
from typing import Annotated, TypedDict

from langchain_community.vectorstores import FAISS
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from config import Settings, settings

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


# --------------------------------------------------------------------- prompts
REWRITE = ChatPromptTemplate.from_messages([
    ("system", "Rewrite the user's latest question as a standalone search query, resolving references "
               "using the chat history. Do NOT answer it. If already standalone, return it unchanged."),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])

GRADE = ChatPromptTemplate.from_messages([
    ("system", "You grade retrieved passages for a question-answering system. Mark the passage relevant "
               "only if it contains facts that help answer the question. Be strict about topic match."),
    ("human", "Question: {question}\n\nPassage:\n{chunk}"),
])

RETRY = ChatPromptTemplate.from_messages([
    ("system", "A document search returned no relevant passages. Write ONE new search query for the question "
               "that differs from the failed ones: use synonyms, alternate terminology, and likely keywords "
               "from the underlying policy or document. Output only the query."),
    ("human", "Question: {question}\nFailed queries: {tried}"),
])

ANSWER = ChatPromptTemplate.from_messages([
    ("system",
     "Answer the question using the DOCUMENT CONTEXT as the source of facts, citing passages like [1], [2].\n"
     "MEMORY holds notes from earlier conversations with this user; use it only to personalise or resolve "
     "references, never as a source for document facts.\n"
     "If neither contains the answer, say you could not find it. Do not guess. Be concise.\n\n"
     "DOCUMENT CONTEXT:\n{doc_context}\n\nMEMORY:\n{memory_context}"),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])

SUMMARIZE = ChatPromptTemplate.from_messages([
    ("system", "Condense this exchange into ONE self-contained sentence a future assistant could use as a "
               "memory (what the user asked/needs and the key fact answered). No pronouns like 'it' or 'that'."),
    ("human", "User: {question}\nAssistant: {answer}"),
])


def _fmt_docs(chunks: list[dict]) -> str:
    if not chunks:
        return "(no relevant document passages were found)"
    out = []
    for i, c in enumerate(chunks, 1):
        page = f", page {c['page']}" if c.get("page") else ""
        out.append(f"[{i}] ({c['source']}{page})\n{c['content']}")
    return "\n\n".join(out)


# ----------------------------------------------------------------------- graph
class RAGGraph:
    def __init__(self, cfg: Settings = settings):
        cfg.validate()
        if not Path(cfg.index_dir).exists():
            raise FileNotFoundError(f"No index at '{cfg.index_dir}'. Run: python main.py ingest")
        self.cfg = cfg
        emb = OpenAIEmbeddings(model=cfg.embedding_model, api_key=cfg.openai_api_key)
        self.docs = FAISS.load_local(cfg.index_dir, emb, allow_dangerous_deserialization=True)
        self.memory = _memory(emb, cfg)

        llm = ChatOpenAI(model=cfg.chat_model, api_key=cfg.openai_api_key, temperature=0)
        parse = StrOutputParser()
        self.rewrite_chain = REWRITE | llm | parse
        self.grader = GRADE | llm.with_structured_output(Grade)
        self.retry_chain = RETRY | llm | parse
        self.answer_chain = ANSWER | llm | parse
        self.summarize_chain = SUMMARIZE | llm | parse
        self.graph = self._build()

    # ---- nodes: each returns only the state keys it changes -------------
    def rewrite_query(self, state: GraphState) -> dict:
        history = state.get("messages", [])[-2 * self.cfg.max_history_turns:]
        q = state["question"]
        standalone = self.rewrite_chain.invoke({"history": history, "question": q}) if history else q
        return {"search_query": standalone, "tried_queries": [standalone], "retries": 0,
                "trace": [f"rewrite_query  -> '{standalone}'"]}

    def recall_memory(self, state: GraphState) -> dict:
        mems = self.memory.recall(state["search_query"], state.get("user_id", "default"))
        return {"memories": mems, "trace": state["trace"] + [f"recall_memory  -> {len(mems)} long-term memory hit(s)"]}

    def retrieve_docs(self, state: GraphState) -> dict:
        q = state["search_query"]
        hits = self.docs.similarity_search_with_relevance_scores(q, k=self.cfg.top_k)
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
            grades = self.grader.batch([{"question": standalone, "chunk": c["content"]} for c in cands])
            kept = [c for c, g in zip(cands, grades) if g.relevant]
        else:
            kept = []
        # Re-rank: LLM-approved chunks ordered by vector similarity, truncated to the best few
        kept = sorted(kept, key=lambda c: c["score"], reverse=True)[: self.cfg.rerank_keep]
        return {"relevant": kept,
                "trace": state["trace"] + [f"grade_docs     -> {len(kept)}/{len(cands)} chunk(s) judged relevant"]}

    def transform_query(self, state: GraphState) -> dict:
        tried = state["tried_queries"]
        new_q = self.retry_chain.invoke({"question": tried[0], "tried": "; ".join(tried)}).strip().strip('"')
        return {"search_query": new_q, "tried_queries": tried + [new_q], "retries": state["retries"] + 1,
                "trace": state["trace"] + [f"transform_query -> retry {state['retries'] + 1}/{self.cfg.max_retries}: '{new_q}'"]}

    def generate(self, state: GraphState) -> dict:
        answer = self._answer(state, state["relevant"])
        return {"answer": answer, "grounded": True,
                "trace": state["trace"] + [f"generate       -> answered from {len(state['relevant'])} document chunk(s)"]}

    def fallback(self, state: GraphState) -> dict:
        """Retries exhausted with no relevant docs: answer from memory if any, else say so."""
        if state.get("memories"):
            answer, note = self._answer(state, []), "answered from long-term memory only"
        else:
            answer, note = NO_ANSWER, "no docs, no memory -> admitted not found"
        return {"answer": answer, "grounded": False, "relevant": [],
                "trace": state["trace"] + [f"fallback       -> {note}"]}

    def update_memory(self, state: GraphState, config: RunnableConfig) -> dict:
        """Memory WRITE POLICY: store a one-sentence summary only for grounded, non-trivial, non-duplicate turns."""
        q, a = state["question"], state["answer"]
        if not state["grounded"]:
            decision = "discarded (answer not grounded in documents)"
        elif len(q.strip()) < 15:
            decision = "discarded (trivial turn)"
        else:
            summary = self.summarize_chain.invoke({"question": q, "answer": a})
            thread_id = config.get("configurable", {}).get("thread_id", "default")
            stored = self.memory.remember(summary, state.get("user_id", "default"), thread_id)
            decision = f"stored: {summary}" if stored else "skipped (near-duplicate memory)"
        return {"messages": [HumanMessage(q), AIMessage(a)],
                "trace": state["trace"] + [f"update_memory  -> {decision}"]}

    # ---- helpers / routing ----------------------------------------------
    def _answer(self, state: GraphState, chunks: list[dict]) -> str:
        mems = state.get("memories") or []
        history = state.get("messages", [])[-2 * self.cfg.max_history_turns:]
        return self.answer_chain.invoke({
            "doc_context": _fmt_docs(chunks),
            "memory_context": "\n".join(f"- {m}" for m in mems) or "(none)",
            "history": history, "question": state["question"]})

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
