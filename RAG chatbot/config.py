"""Environment-based configuration for the RAG chatbot."""
import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    chat_model: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    embedding_model: str = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
    docs_dir: str = os.getenv("DOCS_DIR", "sample_docs")
    index_dir: str = os.getenv("INDEX_DIR", "faiss_index")
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1000"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))
    top_k: int = int(os.getenv("TOP_K", "4"))
    score_threshold: float = float(os.getenv("SCORE_THRESHOLD", "0.20"))
    max_history_turns: int = int(os.getenv("MAX_HISTORY_TURNS", "5"))

    def validate(self) -> None:
        if not self.gemini_api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Copy .env.example to .env and add your Gemini API key."
            )


settings = Settings()
