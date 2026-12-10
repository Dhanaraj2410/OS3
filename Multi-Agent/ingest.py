"""Document ingestion: load PDF/TXT -> chunk -> embed -> persist FAISS index."""
import logging
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import Settings, settings
from core.embeddings import (
    IndexCompatibilityError,
    LocalEmbeddings,
    archive_incompatible_index,
    load_faiss_index,
    save_faiss_index,
)

log = logging.getLogger(__name__)
SUPPORTED = {".pdf", ".txt", ".md"}


def load_documents(docs_dir: str) -> list[Document]:
    """Load every supported file under docs_dir. Bad files are skipped, not fatal."""
    root = Path(docs_dir)
    if not root.exists():
        raise FileNotFoundError(f"Docs directory not found: {root}")

    docs: list[Document] = []
    # Keep the default collection predictable: recursive discovery can pull in
    # dependency metadata when DOCS_DIR points at the project root.
    for path in sorted(root.iterdir()):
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
    cfg.validate_embeddings()
    docs = load_documents(cfg.docs_dir)
    chunks = split_documents(docs, cfg)
    embeddings = LocalEmbeddings(cfg.embedding_model)
    store = FAISS.from_documents(chunks, embeddings)
    save_faiss_index(store, cfg.index_dir, embeddings)
    log.info("Indexed %d chunks from %d source sections -> %s", len(chunks), len(docs), cfg.index_dir)
    return len(chunks)


def load_document_index(cfg: Settings = settings):
    """Load a compatible index, rebuilding an existing stale index from source documents."""
    if not (Path(cfg.index_dir) / "index.faiss").is_file():
        raise FileNotFoundError(f"No index at '{cfg.index_dir}'. Run: python main.py ingest")
    embeddings = LocalEmbeddings(cfg.embedding_model)
    try:
        return load_faiss_index(cfg.index_dir, embeddings)
    except IndexCompatibilityError as exc:
        log.warning("%s Archiving it and rebuilding from %s.", exc, cfg.docs_dir)
        archive_incompatible_index(cfg.index_dir)
        build_index(cfg)
        return load_faiss_index(cfg.index_dir, embeddings)
