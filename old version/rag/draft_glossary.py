"""[DAY4-RAG] NEW FILE - let the LLM draft the missing Tamil/Hindi/Telugu glossary text (Gen-AI step).
Drafts are marked reviewed=false: a native speaker must check them (see --export-review).

  python rag/draft_glossary.py --langs Tamil Hindi Telugu     # fill every missing explanation
  python rag/draft_glossary.py --limit 5                       # try 5 entries first
  python rag/draft_glossary.py --export-review                 # write one CSV per language for reviewers
Rebuild the index afterwards:  python rag/build_index.py
"""
import argparse
import csv
import json
import re
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from api import pipeline as P  # noqa: E402

GLOSSARY = ROOT / "rag" / "data" / "glossary.json"
CODES = {"Tamil": "ta", "Hindi": "hi", "Telugu": "te"}
SYSTEM = """You write glossary entries that teach programming to school and college students in India.
Explain the programming concept in {language} in at most 30 words, in simple spoken-style words.
Keep programming terms and code (for, while, int, list, print, None, ...) in English. Include a tiny example if it helps.
Return ONLY the explanation text: no quotes, no markdown, no English translation."""


def draft(entry: dict, language: str) -> str:
    messages = [{"role": "system", "content": SYSTEM.format(language=language)},
                {"role": "user", "content": f"Concept: {entry['term']}\nMeaning: {entry['definition_en']}"}]
    text = "".join(P.stream_chat(messages, temperature=0.3)).strip()
    if "[ERROR]" in text:
        raise RuntimeError(text)
    return re.sub(r"^[\"'`]+|[\"'`]+$", "", text)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", nargs="+", default=list(CODES), choices=list(CODES))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--delay", type=float, default=1.0)
    ap.add_argument("--export-review", action="store_true")
    args = ap.parse_args(argv)

    entries = json.loads(GLOSSARY.read_text(encoding="utf-8"))
    if args.export_review:
        for language, code in CODES.items():
            path = ROOT / "rag" / "data" / f"review_{language}.csv"
            with open(path, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                w.writerow(["id", "term", "english_meaning", f"{language}_text", "ok_yes_no", "corrected_text"])
                for e in entries:
                    if e.get(f"explanation_{code}"):
                        w.writerow([e["id"], e["term"], e["definition_en"], e[f"explanation_{code}"], "", ""])
            print("wrote", path.name)
        return

    shutil.copy(GLOSSARY, GLOSSARY.with_suffix(".json.bak"))
    todo = [(e, lang) for e in entries for lang in args.langs if not e.get(f"explanation_{CODES[lang]}")]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(todo)} explanations to draft with {P.PROVIDER}")
    try:
        for n, (entry, lang) in enumerate(todo, 1):
            print(f"[{n}/{len(todo)}] {entry['id']} -> {lang}")
            entry[f"explanation_{CODES[lang]}"] = draft(entry, lang)
            entry["reviewed"] = False
            time.sleep(args.delay)
    except (KeyboardInterrupt, RuntimeError) as e:
        print("Stopped early:", e)
    finally:
        GLOSSARY.write_text(json.dumps(entries, ensure_ascii=False, indent=1), encoding="utf-8")
        print("Saved glossary.json (backup: glossary.json.bak). Now run: python rag/build_index.py")


if __name__ == "__main__":
    main()
