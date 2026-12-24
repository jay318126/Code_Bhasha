"""[DAY4-RAG] NEW FILE - embedding backends. Every backend returns L2-normalised float32 vectors, so the
inner product (FAISS IndexFlatIP) equals cosine similarity.

  ollama : BGE-M3 served by Ollama  (ollama pull bge-m3)        - multilingual, works offline
  bge    : BGE-M3 via sentence-transformers (pip install sentence-transformers; ~2 GB download)
  hash   : hashed character n-grams - NO download, lexical baseline only (understands spelling, not meaning)
  auto   : ollama if bge-m3 is pulled, else bge if installed, else hash
"""
import os
import re
import zlib

import numpy as np
import requests

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "bge-m3")
BGE_MODEL = os.getenv("BGE_MODEL", "BAAI/bge-m3")
HASH_DIM = 4096
_st_model = None


def _normalise(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (m / norms).astype("float32")


def _hash_encode(texts: list[str]) -> np.ndarray:
    out = np.zeros((len(texts), HASH_DIM), dtype="float32")
    for i, text in enumerate(texts):
        text = re.sub(r"\s+", " ", text.lower())
        for n in (2, 3, 4):
            for j in range(len(text) - n + 1):
                out[i, zlib.crc32(text[j:j + n].encode("utf-8")) % HASH_DIM] += 1.0
    return _normalise(np.sqrt(out))


def _ollama_encode(texts: list[str]) -> np.ndarray:
    vectors = []
    for start in range(0, len(texts), 16):
        r = requests.post(f"{OLLAMA_URL}/api/embed", timeout=180,
                          json={"model": OLLAMA_EMBED_MODEL, "input": texts[start:start + 16]})
        r.raise_for_status()
        vectors.extend(r.json()["embeddings"])
    return _normalise(np.array(vectors, dtype="float32"))


def _bge_encode(texts: list[str]) -> np.ndarray:
    global _st_model
    if _st_model is None:
        from sentence_transformers import SentenceTransformer
        _st_model = SentenceTransformer(BGE_MODEL)
    return _normalise(_st_model.encode(texts, batch_size=16, show_progress_bar=False))


def pick_backend(requested: str = "auto") -> str:
    requested = (requested or "auto").lower()
    if requested != "auto":
        return requested
    try:
        names = [m["name"] for m in requests.get(f"{OLLAMA_URL}/api/tags", timeout=2).json().get("models", [])]
        if any(OLLAMA_EMBED_MODEL in n for n in names):
            return "ollama"
    except (requests.RequestException, ValueError):
        pass
    try:
        import sentence_transformers  # noqa: F401
        return "bge"
    except ImportError:
        return "hash"


def encode(texts: list[str], backend: str) -> np.ndarray:
    if backend == "hash":
        return _hash_encode(texts)
    if backend == "ollama":
        return _ollama_encode(texts)
    if backend == "bge":
        return _bge_encode(texts)
    raise ValueError(f"unknown embedding backend '{backend}' (use auto, hash, ollama or bge)")
