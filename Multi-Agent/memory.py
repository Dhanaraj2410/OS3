"""Long-term conversational memory backed by a FAISS vector store.

Write policy lives in graph.py (what gets stored); this class only handles
storage, per-user filtering, duplicate suppression and persistence.
"""
from datetime import datetime, timezone
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from config import Settings, settings
from core.embeddings import (
    IndexCompatibilityError,
    LocalEmbeddings,
    archive_incompatible_index,
    load_faiss_index,
    save_faiss_index,
    similarity_search_with_relevance_scores,
)

class VectorMemory:
    def __init__(self, embeddings: LocalEmbeddings, cfg: Settings = settings):
        self.cfg = cfg
        self.embeddings = embeddings
        self.store: FAISS | None = None
        if (Path(cfg.memory_dir) / "index.faiss").exists():
            try:
                self.store = load_faiss_index(cfg.memory_dir, embeddings)
            except IndexCompatibilityError:
                archive_incompatible_index(cfg.memory_dir)

    def recall(self, query: str, user_id: str) -> list[str]:
        """Semantic recall of past facts for this user above the relevance threshold."""
        if self.store is None:
            return []
        try:
            hits = similarity_search_with_relevance_scores(
                self.store,
                query, k=self.cfg.memory_top_k, filter={"user_id": user_id}, fetch_k=50
            )
        except Exception as exc:
            raise RuntimeError(f"Long-term memory retrieval failed: {exc}") from exc
        return [d.page_content for d, s in hits if s >= self.cfg.memory_threshold]

    def remember(self, text: str, user_id: str, thread_id: str) -> bool:
        """Persist one memory. Returns False if a near-duplicate already exists."""
        if self.store is not None:
            near = similarity_search_with_relevance_scores(
                self.store,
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
        save_faiss_index(self.store, self.cfg.memory_dir, self.embeddings)
        return True
