"""[DAY4-RAG] NEW FILE - find the glossary entries most relevant to a piece of code.

Hybrid ranking: semantic similarity (FAISS inner product) + a small bonus for entries whose `triggers`
(regular expressions such as \\bwhile\\b) match the code, plus a few code-structure checks (recursion,
missing return, nested loops, memory leak). The bonus makes sure concrete pitfalls are found even when
the embedding model does not link raw code to a concept.

Quick test:  python rag/retrieve.py --file my_code.py --lang Tamil
"""
import argparse
import ast
import json
import os                                            # [DAY5-FIX]
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag import embed  # noqa: E402

INDEX_DIR = ROOT / "rag" / "index"
LANG_CODE = {"Tamil": "ta", "Hindi": "hi", "Telugu": "te"}
TRIGGER_BONUS, BONUS_CAP = 0.15, 0.30
_state: dict = {}


def _load() -> dict:
    if _state:
        return _state
    if not (INDEX_DIR / "meta.json").exists():
        from rag import build_index                      # [DAY5-FIX] CHANGED (was: raise error)
        build_index.main(["--backend", os.getenv("EMBED_BACKEND", "auto")])
    meta = json.loads((INDEX_DIR / "meta.json").read_text(encoding="utf-8"))
    _state.update(meta=meta,
                  docs=json.loads((INDEX_DIR / "docs.json").read_text(encoding="utf-8")),
                  vectors=np.load(INDEX_DIR / "vectors.npy"), faiss=None)
    if (INDEX_DIR / "faiss.index").exists():
        try:
            import faiss
            _state["faiss"] = faiss.read_index(str(INDEX_DIR / "faiss.index"))
        except ImportError:
            pass
    return _state


def extra_features(code: str, code_language: str) -> set[str]:
    """Concept ids detected from code structure (things a regex cannot see)."""
    found: set[str] = set()
    if code_language.lower() in ("cpp", "c++", "c") and "new " in code and "delete" not in code and "free(" not in code:
        found.add("memory_leak")                              # Java/Python have garbage collection, so only C/C++
    if code_language.lower() != "python":
        return found
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return found
    loops = (ast.For, ast.While)
    for node in ast.walk(tree):
        if isinstance(node, loops) and any(isinstance(c, loops) for b in node.body for c in ast.walk(b)):
            found.add("nested_loop")
        if isinstance(node, ast.FunctionDef):
            calls_self = any(isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id == node.name
                             for c in ast.walk(node))
            if calls_self:
                found |= {"recursion", "base_case"}
            if not any(isinstance(c, ast.Return) for c in ast.walk(node)) and node.name != "__init__":
                found.add("missing_return")
    return found


def retrieve(code: str, code_language: str = "python", spoken_language: str = "Tamil",
             question: str = "", k: int = 3, pool: int = 20, use_triggers: bool = True) -> list[dict]:
    s = _load()
    docs, vectors = s["docs"], s["vectors"]
    query = embed.encode([f"{question}\n{code}".strip()], s["meta"]["backend"])
    sims = {}
    if s["faiss"] is not None:
        scores, idx = s["faiss"].search(query, min(pool, len(docs)))
        sims = {int(i): float(sc) for sc, i in zip(scores[0], idx[0]) if i >= 0}

    bonus: dict[int, list[str]] = {}
    weight: dict[int, float] = {}
    if use_triggers:
        detected = extra_features(code, code_language)
        for i, d in enumerate(docs):
            hits = [p for p in d.get("triggers", []) if re.search(p, code)]
            w = len(hits) * d.get("trigger_weight", 1.0)      # common-everywhere triggers (print, #include) count less
            if d["id"] in detected:
                hits.append("code-structure")
                w += 1.0
            if hits:
                bonus[i], weight[i] = hits, w
    if s["faiss"] is None:                                   # numpy fallback: exact, same result as IndexFlatIP
        full = vectors @ query[0]
        sims = {int(i): float(full[i]) for i in np.argsort(-full)[:pool]}
    for i in bonus:                                          # triggered entries must be scored even if outside the pool
        sims.setdefault(i, float(vectors[i] @ query[0]))

    ranked = sorted(((sims[i] + min(BONUS_CAP, TRIGGER_BONUS * weight.get(i, 0.0)), i) for i in sims), reverse=True)
    lang = LANG_CODE.get(spoken_language)
    results = []
    for score, i in ranked[:k]:
        d = docs[i]
        results.append({"id": d["id"], "term": d["term"], "category": d["category"], "score": round(score, 3),
                        "sim": round(sims[i], 3), "triggers_hit": bonus.get(i, []),
                        "definition_en": d["definition_en"],
                        "text": d.get(f"explanation_{lang}") or d["definition_en"] if lang else d["definition_en"],
                        "reviewed": bool(d.get("reviewed"))})
    return results


def format_context(hits: list[dict], spoken_language: str) -> str:
    """Text block placed between <reference> tags in the prompt."""
    lines = [f"{n}. {h['term']} - {h['text']}" for n, h in enumerate(hits, 1)]
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True)
    ap.add_argument("--lang", default="Tamil")
    ap.add_argument("--code-lang", default="python")
    ap.add_argument("--k", type=int, default=3)
    a = ap.parse_args()
    for h in retrieve(Path(a.file).read_text(encoding="utf-8"), a.code_lang, a.lang, k=a.k):
        print(f"{h['score']:.3f}  {h['id']:<26} sim={h['sim']:.3f} triggers={len(h['triggers_hit'])}")
