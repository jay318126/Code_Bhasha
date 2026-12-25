"""Day 2 evaluation harness: single-model vs two-model (analyst -> explainer).

Run from the project root:
    python eval/run_eval.py --list-models                 # see which models your key can use
    python eval/run_eval.py --limit 4 --no-judge          # quick smoke test
    python eval/run_eval.py --langs Tamil Hindi           # full run

Gen-AI is used three times here: the explainer LLM, the analyst LLM (two-model config)
and an LLM-as-judge that grades correctness and bug detection.
"""
import argparse
import csv
import json
import random
import re
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from api import pipeline as P                                           # noqa: E402
from api.prompts.templates import build_analyst_messages, build_messages  # noqa: E402

EVAL_DIR = Path(__file__).parent
SNIPPETS_FILE = EVAL_DIR / "snippets.json"
RESULTS_DIR = EVAL_DIR / "results"

SCRIPT_RANGES = {"Tamil": (0x0B80, 0x0BFF), "Hindi": (0x0900, 0x097F), "Telugu": (0x0C00, 0x0C7F)}
SECTIONS = ["## Overview", "## Line-by-line", "## Key concepts", "## Bugs or improvements"]
LANG_OK_MIN = 0.30      # >= 30% of the prose letters must be in the target script
FOREIGN_MAX = 0.02      # <= 2% may be in another Indian script (e.g. Hindi inside Tamil text)

JUDGE_SYSTEM = """You are a strict programming teacher grading an AI tutor's explanation of a program.
The explanation is written in {language}. Grade it against the code.

Return ONLY a JSON object, no other text:
{{"correctness": <1-5>, "language_quality": <1-5>, "bug_reported": <true|false>,
  "bug_correctly_identified": <true|false>, "notes": "<max 20 words>"}}

correctness: 5 = every statement about the code is true, 1 = mostly wrong.
language_quality: 5 = natural, simple {language}; 1 = broken, mixed scripts or unreadable.
bug_reported: does the 'Bugs or improvements' section claim the code has a real problem?
bug_correctly_identified: true only if a known bug is given below AND the explanation names that bug."""


# ----------------------------- automatic metrics -----------------------------
def strip_code(text: str) -> str:
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    return re.sub(r"`[^`]*`", " ", text)


def script_stats(text: str, language: str) -> tuple[float, float]:
    """(share of prose letters in the target script, share in a different Indian script)."""
    letters = [c for c in strip_code(text) if c.isalpha()]
    if not letters or language not in SCRIPT_RANGES:
        return (1.0, 0.0) if language not in SCRIPT_RANGES else (0.0, 0.0)
    lo, hi = SCRIPT_RANGES[language]
    target = sum(lo <= ord(c) <= hi for c in letters)
    foreign = sum(any(a <= ord(c) <= b for name, (a, b) in SCRIPT_RANGES.items() if name != language)
                  for c in letters)
    return target / len(letters), foreign / len(letters)


def meaningful_lines(code: str) -> set[int]:
    return {i for i, line in enumerate(code.splitlines(), 1)
            if line.strip() and not re.fullmatch(r"[{}();\s]*", line)}


def line_coverage(text: str, code: str) -> float:
    wanted = meaningful_lines(code)
    seen = {int(n) for n in re.findall(r"(?:Line|line)\s*(\d+)", text)}
    return len(wanted & seen) / len(wanted) if wanted else 1.0


def concepts_kept(text: str, concepts: list[str]) -> float:
    low = text.lower()
    return sum(c.lower() in low for c in concepts) / len(concepts) if concepts else 1.0


# ----------------------------- LLM calls -----------------------------
def call_llm(messages: list[dict], model: str | None = None, retries: int = 4) -> dict:
    """Run one streamed chat, timing first token and total. Retries on rate limits."""
    for attempt in range(retries):
        t0, first, parts = time.perf_counter(), None, []
        for piece in P.stream_chat(messages, model=model):
            if first is None and piece.strip():
                first = time.perf_counter() - t0
            parts.append(piece)
        text, total = "".join(parts), time.perf_counter() - t0
        if re.search(r"\[ERROR\]", text):
            if "rate limit" in text and attempt < retries - 1:
                wait = 15 * (attempt + 1)
                print(f"      rate limited - waiting {wait}s ...")
                time.sleep(wait)
                continue
            return {"text": text.strip(), "ok": False, "first_token_s": first, "total_s": total}
        return {"text": text.strip(), "ok": True, "first_token_s": first, "total_s": total}
    return {"text": "", "ok": False, "first_token_s": None, "total_s": 0.0}


def run_config(snippet: dict, language: str, config: str, level: str = "beginner") -> dict:
    code, code_lang = snippet["code"], snippet["language"]
    # >>> [DAY4-EVAL] ADDED (start): configs that measure what Day 3 (sandbox) and Day 4 (RAG) add
    if config in ("sandbox", "rag", "full"):
        execution = context = ""
        if config in ("sandbox", "full"):
            _, execution = P.sandbox_execution(code, code_lang)      # Python only; Java/C++ give ""
        if config in ("rag", "full"):
            _, context = P.rag_context(code, code_lang, language)
        r = call_llm(build_messages(code, code_lang, language, level, execution=execution, context=context))
        r["analyst_notes"] = ""
        return r
    # <<< [DAY4-EVAL] ADDED (end)
    if config == "single":
        r = call_llm(build_messages(code, code_lang, language, level))
        r["analyst_notes"] = ""
        return r
    a = call_llm(build_analyst_messages(code, code_lang), model=P.ANALYST_MODEL)
    if not a["ok"]:
        return {"text": a["text"], "ok": False, "first_token_s": None,
                "total_s": a["total_s"], "analyst_notes": ""}
    e = call_llm(build_messages(code, code_lang, language, level, notes=a["text"]))
    return {"text": e["text"], "ok": e["ok"], "analyst_notes": a["text"],
            "first_token_s": (a["total_s"] + e["first_token_s"]) if e["first_token_s"] else None,
            "total_s": a["total_s"] + e["total_s"]}


def parse_json(text: str):
    m = re.search(r"\{.*\}", text, flags=re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


def judge(snippet: dict, language: str, explanation: str) -> dict | None:
    known = snippet["bug_hint"] if snippet["has_bug"] else "none - this program is correct"
    messages = [
        {"role": "system", "content": JUDGE_SYSTEM.format(language=language)},
        {"role": "user", "content": f"CODE ({snippet['language']}):\n```\n{snippet['code']}\n```\n\n"
                                    f"KNOWN BUG: {known}\n\nEXPLANATION:\n{explanation}"},
    ]
    r = call_llm(messages, model=P.JUDGE_MODEL or None)
    return parse_json(r["text"]) if r["ok"] else None


# ----------------------------- scoring + reporting -----------------------------
def score_row(snippet: dict, language: str, config: str, res: dict, use_judge: bool) -> dict:
    row = {"snippet": snippet["id"], "language": language, "config": config,
           "category": snippet["category"], "has_bug": snippet["has_bug"], "ok": res["ok"],
           "first_token_s": res["first_token_s"], "total_s": res["total_s"]}
    if not res["ok"]:
        return row
    text = res["text"]
    target, foreign = script_stats(text, language)
    row.update({
        "sections_ok": all(h in text for h in SECTIONS),
        "language_ok": target >= LANG_OK_MIN and foreign <= FOREIGN_MAX,
        "script_ratio": round(target, 3), "foreign_ratio": round(foreign, 3),
        "concepts_kept": round(concepts_kept(text, snippet["concepts"]), 3),
        "line_coverage": round(line_coverage(text, snippet["code"]), 3),
    })
    if use_judge:
        j = judge(snippet, language, text)
        if j:
            row.update({"correctness": j.get("correctness"), "language_quality": j.get("language_quality"),
                        "bug_reported": j.get("bug_reported"),
                        "bug_correctly_identified": j.get("bug_correctly_identified"),
                        "judge_notes": j.get("notes", "")})
    return row


def mean(values):
    values = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return round(statistics.mean(values), 2) if values else None


def rate(values):
    values = [bool(v) for v in values if v is not None]
    return round(100 * sum(values) / len(values)) if values else None


def summarise(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r["config"], r["language"]), []).append(r)
    out = []
    for (config, language), rs in sorted(groups.items()):
        ok = [r for r in rs if r["ok"]]
        out.append({
            "config": config, "language": language, "runs": len(rs), "failed": len(rs) - len(ok),
            "first_token_s": mean([r["first_token_s"] for r in ok]),
            "total_s": mean([r["total_s"] for r in ok]),
            "sections_%": rate([r.get("sections_ok") for r in ok]),
            "language_ok_%": rate([r.get("language_ok") for r in ok]),
            "concepts_kept": mean([r.get("concepts_kept") for r in ok]),
            "line_cover": mean([r.get("line_coverage") for r in ok]),
            "correct_1to5": mean([r.get("correctness") for r in ok]),
            "lang_1to5": mean([r.get("language_quality") for r in ok]),
            "bug_found_%": rate([r.get("bug_correctly_identified") for r in ok if r["has_bug"]]),
            "false_alarm_%": rate([r.get("bug_reported") for r in ok if not r["has_bug"]]),
        })
    return out


def print_table(summary: list[dict]):
    if not summary:
        return
    cols = list(summary[0].keys())
    widths = {c: max(len(c), *(len(str(r[c])) for r in summary)) for c in cols}
    print("\n" + "  ".join(c.ljust(widths[c]) for c in cols))
    print("  ".join("-" * widths[c] for c in cols))
    for r in summary:
        print("  ".join(str(r[c]).ljust(widths[c]) for c in cols))


def print_decision_hint(summary: list[dict]):
    by = {(s["config"], s["language"]): s for s in summary}
    for lang in sorted({s["language"] for s in summary}):
        a, b = by.get(("single", lang)), by.get(("two_model", lang))
        if not (a and b):
            continue
        def d(key):
            return None if a[key] is None or b[key] is None else round(b[key] - a[key], 2)
        ratio = round(b["total_s"] / a["total_s"], 1) if a["total_s"] and b["total_s"] else None
        print(f"\n[{lang}] two_model vs single -> correctness {d('correct_1to5')}, "
              f"bug_found {d('bug_found_%')} pts, language {d('lang_1to5')}, "
              f"latency x{ratio}")
    print("\nRule of thumb: keep ONE model unless two_model gains >= +0.3 correctness or "
          "+15 bug_found points AND stays under ~2x latency. Confirm with native-speaker ratings.")


def write_human_sheets(rows_with_text: list[dict], n_snippets: int, stamp: str):
    """Blind rating sheets (one per language): config is hidden, shuffled order."""
    rng = random.Random(42)
    ids = sorted({r["snippet"] for r in rows_with_text})
    chosen = set(rng.sample(ids, min(n_snippets, len(ids))))
    key = {}
    for lang in sorted({r["language"] for r in rows_with_text}):
        items = [r for r in rows_with_text if r["language"] == lang and r["ok"] and r["snippet"] in chosen]
        rng.shuffle(items)
        path = RESULTS_DIR / f"human_rating_{lang}_{stamp}.csv"
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["row_id", "snippet", "code", "explanation", "rating_1_to_5", "comment"])
            for i, r in enumerate(items, 1):
                w.writerow([i, r["snippet"], r["code"], r["text"], "", ""])
                key[f"{lang}:{i}"] = r["config"]
        print(f"  rating sheet: {path.name}  ({len(items)} rows)")
    (RESULTS_DIR / f"human_rating_KEY_{stamp}.json").write_text(json.dumps(key, indent=2), encoding="utf-8")


# ----------------------------- main -----------------------------
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", nargs="+", default=["Tamil", "Hindi"])
    ap.add_argument("--configs", nargs="+", default=["single", "two_model"],
                    choices=["single", "two_model", "sandbox", "rag", "full"])   # [DAY4-EVAL] CHANGED (added sandbox, rag, full)
    ap.add_argument("--limit", type=int, default=0, help="only the first N snippets")
    ap.add_argument("--ids", nargs="+", help="only these snippet ids")
    ap.add_argument("--no-judge", action="store_true", help="skip the LLM judge (faster, fewer API calls)")
    ap.add_argument("--delay", type=float, default=1.5, help="seconds to wait between calls")
    ap.add_argument("--human-n", type=int, default=10, help="snippets per language in the rating sheets")
    ap.add_argument("--list-models", action="store_true")
    args = ap.parse_args(argv)

    if args.list_models:
        for m in P.list_models():
            print(m)
        return
    if "two_model" in args.configs and not P.ANALYST_MODEL:
        sys.exit("ANALYST_MODEL is not set. Run with --list-models, pick a code-capable chat model "
                 "and add ANALYST_MODEL=<id> to .env (or use --configs single).")

    snippets = json.loads(SNIPPETS_FILE.read_text(encoding="utf-8"))
    if args.ids:
        snippets = [s for s in snippets if s["id"] in args.ids]
    if args.limit:
        snippets = snippets[:args.limit]

    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    rows, rows_with_text = [], []
    total = len(snippets) * len(args.langs) * len(args.configs)
    print(f"Provider={P.PROVIDER} | model={P.GROQ_MODEL if P.PROVIDER == 'groq' else P.OLLAMA_MODEL} "
          f"| analyst={P.ANALYST_MODEL or '-'} | runs={total} | judge={'off' if args.no_judge else 'on'}")
    n = 0
    try:
        for s in snippets:
            for lang in args.langs:
                for cfg in args.configs:
                    n += 1
                    print(f"[{n}/{total}] {s['id']} | {lang} | {cfg}")
                    res = run_config(s, lang, cfg)
                    row = score_row(s, lang, cfg, res, use_judge=not args.no_judge)
                    rows.append(row)
                    rows_with_text.append({**row, "code": s["code"], "text": res["text"],
                                           "analyst_notes": res.get("analyst_notes", "")})
                    if not res["ok"]:
                        print(f"      FAILED: {res['text'][:150]}")
                    time.sleep(args.delay)
    except KeyboardInterrupt:
        print("\nInterrupted - saving what was finished.")
    finally:
        if rows:
            (RESULTS_DIR / f"run_{stamp}.json").write_text(
                json.dumps(rows_with_text, ensure_ascii=False, indent=2), encoding="utf-8")
            summary = summarise(rows)
            with open(RESULTS_DIR / f"summary_{stamp}.csv", "w", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
                w.writeheader()
                w.writerows(summary)
            print_table(summary)
            print_decision_hint(summary)
            print(f"\nSaved to eval/results/ (stamp {stamp}):")
            write_human_sheets(rows_with_text, args.human_n, stamp)


if __name__ == "__main__":
    main()
