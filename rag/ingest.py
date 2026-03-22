"""Load local .md / .txt files, chunk, embed into Chroma, refresh kb_index.json."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import project_root, settings
from rag.store import get_vectorstore


TEXT_GLOBS = ("*.md", "*.txt")


def _read_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def load_kb_files(kb_dir: Path) -> list[Document]:
    docs: list[Document] = []
    for pattern in TEXT_GLOBS:
        for fp in sorted(kb_dir.glob(pattern)):
            if fp.is_file():
                text = _read_text_file(fp)
                doc_id = fp.stem
                docs.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": fp.name,
                            "doc_id": doc_id,
                            "path": str(fp.resolve()),
                        },
                    )
                )
    return docs


def chunk_documents(documents: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=80,
        separators=["\n\n", "\n", "。", " ", ""],
    )
    return splitter.split_documents(documents)


def write_kb_index(chunked: list[Document]) -> None:
    root = project_root()
    index_path = root / "data" / "kb_index.json"
    by_doc: dict[str, dict] = {}
    for d in chunked:
        doc_id = str(d.metadata.get("doc_id") or "unknown")
        src = str(d.metadata.get("source") or "")
        if doc_id not in by_doc:
            by_doc[doc_id] = {
                "doc_id": doc_id,
                "filename": src,
                "chunk_count": 0,
            }
        by_doc[doc_id]["chunk_count"] += 1

    payload = {
        "documents": list(by_doc.values()),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    index_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def ingest_kb() -> dict:
    """Scan data/kb, re-index entire collection (simple demo strategy)."""
    root = project_root()
    kb_dir = root / "data" / "kb"
    kb_dir.mkdir(parents=True, exist_ok=True)

    raw_docs = load_kb_files(kb_dir)
    if not raw_docs:
        vs = get_vectorstore()
        try:
            vs.delete_collection()
        except Exception:
            pass
        get_vectorstore.cache_clear()
        write_kb_index([])
        return {"ok": True, "files": 0, "chunks": 0}

    chunked = chunk_documents(raw_docs)

    vs = get_vectorstore()
    try:
        vs.delete_collection()
    except Exception:
        pass
    get_vectorstore.cache_clear()
    vs = get_vectorstore()
    vs.add_documents(chunked, ids=[str(uuid.uuid4()) for _ in chunked])

    write_kb_index(chunked)
    return {
        "ok": True,
        "files": len(raw_docs),
        "chunks": len(chunked),
    }
