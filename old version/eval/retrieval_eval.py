"""[DAY4-EVAL] NEW FILE - how good is the glossary search?  Run from the project root:
    python eval/retrieval_eval.py            # hybrid (semantic + triggers)
    python eval/retrieval_eval.py --no-triggers   # semantic only, to see what the triggers add
recall@k = share of the expected concepts (key `rag_expect` in snippets.json) found in the top k."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.retrieve import _load, retrieve  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-triggers", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)
    snippets = [s for s in json.loads((ROOT / "eval" / "snippets.json").read_text(encoding="utf-8"))
                if s.get("rag_expect")]
    meta = _load()["meta"]
    print(f"backend={meta['backend']} engine={meta['engine']} triggers={'off' if args.no_triggers else 'on'} "
          f"queries={len(snippets)}")
    totals = {3: [], 5: []}
    any3 = []
    for s in snippets:
        hits = retrieve(s["code"], s["language"], "English", k=5, use_triggers=not args.no_triggers)
        ids = [h["id"] for h in hits]
        want = set(s["rag_expect"])
        for k in totals:
            totals[k].append(len(want & set(ids[:k])) / len(want))
        any3.append(bool(want & set(ids[:3])))
        if args.verbose or len(want & set(ids[:5])) < len(want):
            print(f"  {s['id']:<8} want={sorted(want)}  top5={ids}")
    print(f"recall@3 = {sum(totals[3]) / len(snippets):.2f} | recall@5 = {sum(totals[5]) / len(snippets):.2f} "
          f"| at-least-one-right in top3 = {100 * sum(any3) / len(snippets):.0f}%")
    return sum(totals[5]) / len(snippets)


if __name__ == "__main__":
    main()
