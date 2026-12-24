"""[DAY4-RAG] NEW FILE - build the search index from rag/data/glossary.json.
Run from the project root:  python rag/build_index.py [--backend auto|hash|ollama|bge]
Creates rag/index/{vectors.npy, faiss.index, docs.json, meta.json}. Rebuild after editing the glossary."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag import embed  # noqa: E402

DATA = ROOT / "rag" / "data" / "glossary.json"
INDEX_DIR = ROOT / "rag" / "index"
LANGS = {"ta": "Tamil", "hi": "Hindi", "te": "Telugu"}


def doc_text(entry: dict) -> str:
    """One searchable text per glossary entry: English + every available language."""
    parts = [entry["term"], entry["definition_en"]]
    parts += [entry[f"explanation_{c}"] for c in LANGS if entry.get(f"explanation_{c}")]
    return ". ".join(parts)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="auto")
    args = ap.parse_args(argv)

    entries = json.loads(DATA.read_text(encoding="utf-8"))
    ids = [e["id"] for e in entries]
    assert len(ids) == len(set(ids)), "duplicate ids in glossary.json"
    for e in entries:
        for field in ("id", "term", "definition_en"):
            assert e.get(field), f"entry {e.get('id')} is missing '{field}'"

    backend = embed.pick_backend(args.backend)
    print(f"Embedding {len(entries)} entries with backend '{backend}' ...")
    t0 = time.perf_counter()
    vectors = embed.encode([doc_text(e) for e in entries], backend)

    INDEX_DIR.mkdir(exist_ok=True)
    np.save(INDEX_DIR / "vectors.npy", vectors)
    try:
        import faiss
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        faiss.write_index(index, str(INDEX_DIR / "faiss.index"))
        engine = "faiss.IndexFlatIP"
    except ImportError:
        (INDEX_DIR / "faiss.index").unlink(missing_ok=True)
        engine = "numpy (faiss-cpu not installed; same exact search)"
    (INDEX_DIR / "docs.json").write_text(json.dumps(entries, ensure_ascii=False), encoding="utf-8")
    (INDEX_DIR / "meta.json").write_text(json.dumps(
        {"backend": backend, "dim": int(vectors.shape[1]), "count": len(entries), "engine": engine,
         "built_at": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2), encoding="utf-8")

    print(f"Done in {time.perf_counter() - t0:.1f}s | engine: {engine} | dim {vectors.shape[1]}")
    for code, name in LANGS.items():
        have = sum(bool(e.get(f"explanation_{code}")) for e in entries)
        print(f"  {name:<7} text: {have}/{len(entries)} entries")
    print(f"  reviewed by a native speaker: {sum(bool(e.get('reviewed')) for e in entries)}/{len(entries)}")


if __name__ == "__main__":
    main()
