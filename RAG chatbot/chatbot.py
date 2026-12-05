"""Retrieval + generation pipeline with conversation memory."""
from dataclasses import dataclass, field
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from config import Settings, settings

REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Rewrite the user's latest question as a standalone search query, using the chat history "
     "to resolve pronouns and references (e.g. 'it', 'that policy'). Do NOT answer it. "
     "If it is already standalone, return it unchanged."),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])

ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a helpful assistant that answers questions using ONLY the provided context.\n"
     "Rules:\n"
     "- If the answer is not in the context, say you could not find it in the documents. Do not guess.\n"
     "- Be concise and accurate. Cite sources inline like [1], [2] matching the context numbers.\n"
     "- Use the chat history only to understand follow-up questions, not as a source of facts.\n\n"
     "Context:\n{context}"),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])

NO_CONTEXT_REPLY = "I couldn't find anything relevant to that in the loaded documents."


@dataclass
class RAGResponse:
    answer: str
    standalone_question: str
    sources: list[dict] = field(default_factory=list)  # [{source, page, score, snippet}]


class RAGChatbot:
    def __init__(self, cfg: Settings = settings):
        cfg.validate()
        if not Path(cfg.index_dir).exists():
            raise FileNotFoundError(f"No index at '{cfg.index_dir}'. Run: python main.py ingest")
        self.cfg = cfg
        embeddings = OpenAIEmbeddings(model=cfg.embedding_model, api_key=cfg.openai_api_key)
        # allow_dangerous_deserialization is safe here: we only load an index we created ourselves.
        self.store = FAISS.load_local(cfg.index_dir, embeddings, allow_dangerous_deserialization=True)
        llm = ChatOpenAI(model=cfg.chat_model, api_key=cfg.openai_api_key, temperature=0)
        self.rewrite_chain = REWRITE_PROMPT | llm | StrOutputParser()
        self.answer_chain = ANSWER_PROMPT | llm | StrOutputParser()
        self.history: list[BaseMessage] = []

    # ---- retrieval -------------------------------------------------------
    def retrieve(self, query: str) -> list[tuple[Document, float]]:
        """Top-k semantic search, dropping chunks below the relevance threshold."""
        results = self.store.similarity_search_with_relevance_scores(query, k=self.cfg.top_k)
        return [(d, s) for d, s in results if s >= self.cfg.score_threshold]

    @staticmethod
    def _format_context(hits: list[tuple[Document, float]]) -> str:
        blocks = []
        for i, (doc, _) in enumerate(hits, 1):
            page = doc.metadata.get("page")
            loc = f"{doc.metadata.get('source', 'unknown')}" + (f", page {page + 1}" if isinstance(page, int) else "")
            blocks.append(f"[{i}] ({loc})\n{doc.page_content}")
        return "\n\n".join(blocks)

    # ---- generation ------------------------------------------------------
    def ask(self, question: str) -> RAGResponse:
        question = question.strip()
        if not question:
            raise ValueError("Question must not be empty.")

        # 1. Make follow-ups self-contained so retrieval works ("what about its deadline?")
        standalone = (
            self.rewrite_chain.invoke({"history": self.history, "question": question})
            if self.history else question
        )

        # 2. Retrieve
        hits = self.retrieve(standalone)

        # 3. Generate (or refuse politely if nothing relevant was found)
        if not hits:
            answer, sources = NO_CONTEXT_REPLY, []
        else:
            answer = self.answer_chain.invoke({
                "context": self._format_context(hits),
                "history": self.history,
                "question": question,
            })
            sources = [{
                "source": d.metadata.get("source"),
                "page": d.metadata.get("page", -1) + 1 if isinstance(d.metadata.get("page"), int) else None,
                "score": round(float(s), 3),
                "snippet": d.page_content[:160].replace("\n", " ") + "...",
            } for d, s in hits]

        self._remember(question, answer)
        return RAGResponse(answer=answer, standalone_question=standalone, sources=sources)

    # ---- memory ----------------------------------------------------------
    def _remember(self, question: str, answer: str) -> None:
        self.history += [HumanMessage(question), AIMessage(answer)]
        self.history = self.history[-2 * self.cfg.max_history_turns:]  # sliding window

    def reset(self) -> None:
        self.history.clear()
