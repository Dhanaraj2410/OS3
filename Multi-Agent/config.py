"""Environment-based configuration."""
import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

DEFAULT_CHAT_MODEL = "gemini-2.5-flash"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _configured_chat_model() -> str:
    model = os.getenv("CHAT_MODEL", DEFAULT_CHAT_MODEL).strip()
    return model if model.lower().startswith("gemini-") else DEFAULT_CHAT_MODEL


def _configured_embedding_model() -> str:
    model = os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL).strip()
    return DEFAULT_EMBEDDING_MODEL if model.lower().startswith("text-embedding-") else model


@dataclass(frozen=True)
class Settings:
    llm_provider: str = os.getenv("LLM_PROVIDER", "gemini")
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    chat_model: str = _configured_chat_model()
    gemini_max_retries: int = int(os.getenv("GEMINI_MAX_RETRIES", "5"))
    gemini_timeout_seconds: float = float(os.getenv("GEMINI_TIMEOUT_SECONDS", "30"))
    embedding_provider: str = os.getenv("EMBEDDING_PROVIDER", "local")
    embedding_model: str = _configured_embedding_model()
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

    def validate_llm(self) -> None:
        if self.llm_provider.lower() != "gemini":
            raise RuntimeError(f"Unsupported LLM_PROVIDER '{self.llm_provider}'; use 'gemini'.")
        if not self.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is not set. Add it to .env; see .env.example.")

    def validate_embeddings(self) -> None:
        if self.embedding_provider.lower() != "local":
            raise RuntimeError(
                f"Unsupported EMBEDDING_PROVIDER '{self.embedding_provider}'; use 'local'."
            )

    def validate(self) -> None:
        self.validate_llm()
        self.validate_embeddings()


settings = Settings()
