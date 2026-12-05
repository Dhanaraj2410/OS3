"""Long-term conversational memory backed by a FAISS vector store.

Write policy lives in graph.py (what gets stored); this class only handles
storage, per-user filtering, duplicate suppression and persistence.
"""
from datetime import datetime, timezone
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from config import Settings, settings


class VectorMemory:
    def __init__(self, embeddings, cfg: Settings = settings):
        self.cfg = cfg
        self.embeddings = embeddings
        self.store: FAISS | None = None
        if (Path(cfg.memory_dir) / "index.faiss").exists():
            # Index was created by this app, so deserialization is safe.
            self.store = FAISS.load_local(cfg.memory_dir, embeddings, allow_dangerous_deserialization=True)

    def recall(self, query: str, user_id: str) -> list[str]:
        """Semantic recall of past facts for this user above the relevance threshold."""
        if self.store is None:
            return []
        try:
            hits = self.store.similarity_search_with_relevance_scores(
                query, k=self.cfg.memory_top_k, filter={"user_id": user_id}, fetch_k=50
            )
        except Exception:
            return []  # memory is best-effort; never break the main pipeline
        return [d.page_content for d, s in hits if s >= self.cfg.memory_threshold]

    def remember(self, text: str, user_id: str, thread_id: str) -> bool:
        """Persist one memory. Returns False if a near-duplicate already exists."""
        if self.store is not None:
            near = self.store.similarity_search_with_relevance_scores(
                text, k=1, filter={"user_id": user_id}, fetch_k=50
            )
            if near and near[0][1] >= self.cfg.memory_dup_threshold:
                return False
        doc = Document(
            page_content=text,
            metadata={"user_id": user_id, "thread_id": thread_id,
                      "ts": datetime.now(timezone.utc).isoformat(timespec="seconds")},
        )
        if self.store is None:
            self.store = FAISS.from_documents([doc], self.embeddings)
        else:
            self.store.add_documents([doc])
        self.store.save_local(self.cfg.memory_dir)
        return True
