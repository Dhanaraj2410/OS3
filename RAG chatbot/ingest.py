"""Document ingestion: load PDF/TXT -> chunk -> embed -> persist FAISS index."""
import logging
from pathlib import Path

from google.api_core.exceptions import (
    GoogleAPIError,
    PermissionDenied,
    ResourceExhausted,
    Unauthenticated,
)
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import Settings, settings

log = logging.getLogger(__name__)
SUPPORTED = {".pdf", ".txt", ".md"}


def load_documents(docs_dir: str) -> list[Document]:
    """Load every supported file under docs_dir. Bad files are skipped, not fatal."""
    root = Path(docs_dir)
    if not root.exists():
        raise FileNotFoundError(f"Docs directory not found: {root}")

    docs: list[Document] = []
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in SUPPORTED:
            continue
        try:
            loader = PyPDFLoader(str(path)) if path.suffix.lower() == ".pdf" else TextLoader(str(path), encoding="utf-8")
            loaded = loader.load()
        except Exception as exc:  # corrupt PDF, encoding issue, etc.
            log.warning("Skipping %s: %s", path.name, exc)
            continue
        for d in loaded:
            d.metadata["source"] = path.name  # clean filename for citations
        docs.extend(loaded)
        log.info("Loaded %s (%d page(s)/section(s))", path.name, len(loaded))

    if not docs:
        raise ValueError(f"No readable PDF/TXT documents found in {root}")
    return docs


def split_documents(docs: list[Document], cfg: Settings = settings) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],  # prefer paragraph, then sentence boundaries
    )
    chunks = splitter.split_documents(docs)
    for i, c in enumerate(chunks):
        c.metadata["chunk_id"] = i
    return chunks


def build_index(cfg: Settings = settings) -> int:
    """Run the full ingestion pipeline and persist the vector store. Returns chunk count."""
    cfg.validate()
    docs = load_documents(cfg.docs_dir)
    chunks = split_documents(docs, cfg)
    embeddings = GoogleGenerativeAIEmbeddings(
        model=cfg.embedding_model,
        google_api_key=cfg.gemini_api_key,
    )
    try:
        store = FAISS.from_documents(chunks, embeddings)
    except ResourceExhausted as exc:
        raise RuntimeError(
            "Gemini embedding quota or rate limit reached. Wait a moment and try again."
        ) from exc
    except (PermissionDenied, Unauthenticated) as exc:
        raise RuntimeError(
            "Gemini authentication failed. Check GEMINI_API_KEY and API access."
        ) from exc
    except GoogleAPIError as exc:
        raise RuntimeError(f"Gemini embedding API error: {exc}") from exc
    store.save_local(cfg.index_dir)
    log.info("Indexed %d chunks from %d source sections -> %s", len(chunks), len(docs), cfg.index_dir)
    return len(chunks)
