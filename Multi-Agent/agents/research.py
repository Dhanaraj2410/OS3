"""Research agent: retrieves and summarizes relevant FAISS-indexed documents."""
from langchain_community.vectorstores import FAISS

from config import Settings, settings
from core.embeddings import similarity_search_with_relevance_scores
from core.llm import generate_text
from agents.planner import Plan


class ResearchAgent:
    def __init__(self, cfg: Settings = settings):
        self.cfg = cfg

    def research(self, plan: Plan, store: FAISS) -> tuple[str, list[dict]]:
        hits = similarity_search_with_relevance_scores(
            store, plan.search_query, k=self.cfg.top_k
        )
        evidence = [
            {
                "content": doc.page_content,
                "source": doc.metadata.get("source", "unknown"),
                "page": doc.metadata.get("page"),
                "score": float(score),
            }
            for doc, score in hits
            if score >= self.cfg.min_score
        ]
        evidence = sorted(evidence, key=lambda item: item["score"], reverse=True)[
            : self.cfg.rerank_keep
        ]
        evidence_text = "\n\n".join(
            f"[{i}] ({item['source']})\n{item['content']}"
            for i, item in enumerate(evidence, 1)
        ) or "(No relevant indexed documents were found.)"
        findings = generate_text(
            f"User task: {plan.search_query}\n"
            f"Subtasks: {plan.subtasks}\n\nRetrieved documents:\n{evidence_text}",
            system_instruction=(
                "You are the Research Agent. Return useful, factual research findings for the "
                "task. Clearly distinguish information supported by retrieved documents from "
                "general background knowledge, and do not invent citations."
            ),
            temperature=0.2,
            cfg=self.cfg,
        )
        return findings, evidence
