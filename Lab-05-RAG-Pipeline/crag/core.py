import hashlib
import json
import os
import re
from functools import lru_cache

from chromadb.errors import NotFoundError
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from crag import config


@lru_cache
def get_llm(json_mode: bool = False, model: str | None = None) -> ChatOllama:
    kwargs = {"model": model or config.LLM_MODEL, "base_url": config.OLLAMA_URL, "temperature": 0}
    if json_mode:
        kwargs["format"] = "json"
    return ChatOllama(**kwargs)


@lru_cache
def _open_vectorstore() -> Chroma:
    embeddings = OllamaEmbeddings(model=config.EMBED_MODEL, base_url=config.OLLAMA_URL)
    return Chroma(
        collection_name=config.COLLECTION,
        embedding_function=embeddings,
        persist_directory=config.CHROMA_DIR,
    )


def get_vectorstore() -> Chroma:
    vs = _open_vectorstore()
    try:
        vs._collection.count()
    except NotFoundError:
        # The index was rebuilt by another process (e.g. `python -m crag.ingest --reset`)
        # while this one held the old collection, so reconnect by name.
        _open_vectorstore.cache_clear()
        vs = _open_vectorstore()
    return vs


def ingest_pdfs(paths: list[str]) -> int:
    """Load, chunk and upsert PDFs. Re-ingesting the same file does not create duplicates."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    )
    vs = get_vectorstore()
    total = 0
    for path in paths:
        name = os.path.basename(path)
        chunks = splitter.split_documents(PyMuPDFLoader(path).load())
        ids = []
        for i, chunk in enumerate(chunks):
            page = int(chunk.metadata.get("page", 0)) + 1
            chunk.metadata = {"source": name, "page": page}  # keep metadata Chroma-safe
            ids.append(hashlib.md5(f"{name}|{page}|{i}|{chunk.page_content}".encode()).hexdigest())
        if chunks:
            vs.add_documents(chunks, ids=ids)
            total += len(chunks)
    return total


def list_sources() -> list[str]:
    data = get_vectorstore().get(include=["metadatas"])
    return sorted({m.get("source", "?") for m in data["metadatas"]})


def reset_index() -> None:
    get_vectorstore().delete_collection()
    _open_vectorstore.cache_clear()


def format_docs(docs) -> str:
    return "\n\n".join(
        f"[{i}] ({d.metadata.get('source')}, p.{d.metadata.get('page')})\n{d.page_content}"
        for i, d in enumerate(docs, 1)
    )


def parse_json(text: str) -> dict:
    """Small models sometimes wrap JSON in extra text, so fall back to the first {...} block."""
    try:
        return json.loads(text)
    except Exception:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except Exception:
                pass
    return {}


ABSTAIN_PATTERNS = [
    "could not find enough evidence", "not found in the", "does not contain",
    "do not contain", "doesn't contain", "not mentioned", "no information",
    "cannot answer", "can't answer", "unable to answer", "insufficient",
    "not provided in", "no relevant information",
]


def is_abstention(answer: str) -> bool:
    text = answer.lower()
    return any(p in text for p in ABSTAIN_PATTERNS)