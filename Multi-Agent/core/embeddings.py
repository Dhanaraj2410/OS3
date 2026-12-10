"""Local sentence-transformer embeddings and FAISS index compatibility helpers."""
import json
import logging
import math
from pathlib import Path
from typing import Sequence

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from sentence_transformers import SentenceTransformer

log = logging.getLogger(__name__)
INDEX_METADATA = "embedding_model.json"
EXPECTED_DIMENSION = 384


class LocalEmbeddings(Embeddings):
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            try:
                self._model = SentenceTransformer(self.model_name)
            except Exception as exc:
                raise RuntimeError(
                    f"Could not load local embedding model '{self.model_name}': {exc}"
                ) from exc
            dimension = self._model.get_embedding_dimension()
            if dimension != EXPECTED_DIMENSION:
                raise ValueError(
                    f"Embedding model '{self.model_name}' has dimension {dimension}; "
                    f"expected {EXPECTED_DIMENSION}."
                )
        return self._model

    def _embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            vectors = self.model.encode(
                list(texts), normalize_embeddings=True, convert_to_numpy=True
            )
        except Exception as exc:
            raise RuntimeError(f"Local embedding generation failed: {exc}") from exc
        return vectors.astype("float32").tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts)

    def embed_query(self, text: str) -> list[float]:
        if not text.strip():
            raise ValueError("Embedding query must not be empty.")
        return self._embed([text])[0]


class IndexCompatibilityError(ValueError):
    """Raised when a persisted FAISS index was built with other embeddings."""


def save_faiss_index(store: FAISS, index_dir: str | Path, embeddings: LocalEmbeddings) -> None:
    path = Path(index_dir)
    path.mkdir(parents=True, exist_ok=True)
    store.save_local(str(path))
    metadata = {
        "provider": "local",
        "model": embeddings.model_name,
        "dimension": EXPECTED_DIMENSION,
    }
    (path / INDEX_METADATA).write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )


def load_faiss_index(index_dir: str | Path, embeddings: LocalEmbeddings) -> FAISS:
    path = Path(index_dir)
    metadata_path = path / INDEX_METADATA
    if not metadata_path.is_file():
        raise IndexCompatibilityError(
            f"FAISS index '{path}' has no embedding metadata and may contain incompatible "
            "vectors. Rebuild it with `python main.py ingest`."
        )
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise IndexCompatibilityError(
            f"Could not read FAISS metadata at '{metadata_path}': {exc}"
        ) from exc
    expected = {
        "provider": "local",
        "model": embeddings.model_name,
        "dimension": EXPECTED_DIMENSION,
    }
    if metadata != expected:
        raise IndexCompatibilityError(
            f"FAISS index '{path}' uses incompatible embeddings. "
            "Rebuild it with `python main.py ingest`."
        )
    try:
        store = FAISS.load_local(
            str(path), embeddings, allow_dangerous_deserialization=True
        )
    except Exception as exc:
        raise IndexCompatibilityError(
            f"Could not load FAISS index '{path}'; rebuild it with `python main.py ingest`: {exc}"
        ) from exc
    if store.index.d != EXPECTED_DIMENSION:
        raise IndexCompatibilityError(
            f"FAISS index dimension is {store.index.d}; expected {EXPECTED_DIMENSION}. "
            "Rebuild the index with `python main.py ingest`."
        )
    return store


def similarity_search_with_relevance_scores(
    store: FAISS, query: str, k: int, **kwargs
) -> list[tuple[Document, float]]:
    """Convert FAISS squared-L2 distances for normalized vectors to [0, 1] scores."""
    hits = store.similarity_search_with_score(query, k=k, **kwargs)
    return [
        (document, max(0.0, min(1.0, 1.0 - math.sqrt(max(float(distance), 0.0)) / math.sqrt(2))))
        for document, distance in hits
    ]


def archive_incompatible_index(index_dir: str | Path) -> Path:
    """Move a stale index aside without deleting its persisted data."""
    path = Path(index_dir)
    suffix = 1
    while True:
        backup = path.with_name(f"{path.name}.incompatible-{suffix}")
        if not backup.exists():
            break
        suffix += 1
    path.rename(backup)
    log.warning("Archived incompatible FAISS index at %s", backup)
    return backup