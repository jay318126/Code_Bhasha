"""[DAY5-RAG] NEW FILE - vector store and retriever for the student's uploaded documents.
Reuses the Day 4 embedding backends (rag/embed.py)."""
import json
import os
from pathlib import Path

import numpy as np

from rag import embed

STORE = Path(__file__).resolve().parent / "index" / "user_docs"
CHUNK, OVERLAP = 800, 150


def backend() -> str:                                                # [DAY5-RAG]
    return embed.pick_backend(os.getenv("EMBED_BACKEND", "auto"))


def _load():                                                         # [DAY5-RAG] (chunks, vectors, backend)
    try:
        meta = json.loads(STORE.with_suffix(".json").read_text(encoding="utf-8"))
        return meta["chunks"], np.load(STORE.with_suffix(".npy")), meta["backend"]
    except (FileNotFoundError, ValueError, KeyError):
        return [], None, None


def _save(chunks, vectors, name):                                    # [DAY5-RAG]
    STORE.parent.mkdir(exist_ok=True)
    np.save(STORE.with_suffix(".npy"), vectors)
    STORE.with_suffix(".json").write_text(json.dumps({"chunks": chunks, "backend": name},
                                                     ensure_ascii=False), encoding="utf-8")


def add_document(source: str, text: str) -> int:                     # [DAY5-RAG] split -> vectors -> store
    new = [{"source": source, "text": text[i:i + CHUNK]}
           for i in range(0, max(len(text) - OVERLAP, 1), CHUNK - OVERLAP)]
    old, vectors, used = _load()
    keep = [i for i, c in enumerate(old) if c["source"] != source]   # re-upload replaces the old copy
    now = backend()
    parts = []
    if keep:
        parts.append(vectors[keep] if used == now else embed.encode([old[i]["text"] for i in keep], now))
    parts.append(embed.encode([c["text"] for c in new], now))
    _save([old[i] for i in keep] + new, np.vstack(parts), now)
    return len(new)


def search(query: str, k: int = 3) -> list[dict]:                    # [DAY5-RAG] retriever
    chunks, vectors, used = _load()
    if not chunks:
        return []
    q = embed.encode([query], used)
    try:
        import faiss
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        ids = [int(i) for i in index.search(q, min(k, len(chunks)))[1][0]]
    except ImportError:
        ids = [int(i) for i in np.argsort(-(vectors @ q[0]))[:k]]
    return [chunks[i] for i in ids]


def sources() -> list[str]:                                          # [DAY5-RAG]
    return sorted({c["source"] for c in _load()[0]})


def clear() -> None:                                                 # [DAY5-RAG]
    for suffix in (".json", ".npy"):
        STORE.with_suffix(suffix).unlink(missing_ok=True)
