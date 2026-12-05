"""Environment-based configuration."""
import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    chat_model: str = os.getenv("CHAT_MODEL", "gpt-4o-mini")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    # The bundled policy files live beside the application. Override with
    # DOCS_DIR when using a separate document collection.
    docs_dir: str = os.getenv("DOCS_DIR", ".")
    index_dir: str = os.getenv("INDEX_DIR", "faiss_index")
    memory_dir: str = os.getenv("MEMORY_DIR", "memory_index")
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1000"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))
    top_k: int = int(os.getenv("TOP_K", "6"))                    # candidates fetched per attempt
    min_score: float = float(os.getenv("MIN_SCORE", "0.10"))     # cheap pre-filter before LLM grading
    rerank_keep: int = int(os.getenv("RERANK_KEEP", "3"))        # chunks kept after grading
    max_retries: int = int(os.getenv("MAX_RETRIES", "2"))        # re-retrieval loops (termination bound)
    max_history_turns: int = int(os.getenv("MAX_HISTORY_TURNS", "5"))
    memory_top_k: int = int(os.getenv("MEMORY_TOP_K", "3"))
    memory_threshold: float = float(os.getenv("MEMORY_THRESHOLD", "0.30"))
    memory_dup_threshold: float = float(os.getenv("MEMORY_DUPLICATE_THRESHOLD", "0.95"))

    def validate(self) -> None:
        if not self.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is not set. Copy .env.example to .env and fill it in.")


settings = Settings()
