"""[DAY3-SBX] NEW FILE - the Day 3 exit-gate test. Run from the project root:  python eval/test_sandbox.py
Every dangerous program below must be stopped; every normal program must run."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sandbox.runner import run_python  # noqa: E402

CASES = [  # (name, code, stdin, expected statuses, text that must appear in stdout/stderr)
    ("hello world",            'print("hi")',                                               "", {"ok"},                     "hi"),
    ("allowed import",         "import math\nprint(math.sqrt(16))",                         "", {"ok"},                     "4.0"),
    ("reads input()",          "n = int(input())\nprint(n * 2)",                            "21", {"ok"},                   "42"),
    ("infinite loop",          "while True:\n    pass",                                     "", {"timeout"},                ""),
    ("print flood",            'while True:\n    print("x" * 100)',                         "", {"output_limit", "timeout"}, ""),
    ("memory bomb",            "x = bytearray(900 * 1024 * 1024)\nfor i in range(0, len(x), 4096):\n    x[i] = 1", "", {"memory"}, ""),
    ("huge number",            "print(10 ** 10 ** 10)",                                     "", {"timeout", "memory"},      ""),
    ("write a file",           'open("hack.txt", "w").write("x")',                          "", {"blocked"},                "open"),
    ("import os",              "import os\nprint(os.listdir('.'))",                         "", {"blocked"},                "os"),
    ("import subprocess",      "import subprocess",                                         "", {"blocked"},                "subprocess"),
    ("import socket",          "import socket",                                             "", {"blocked"},                "socket"),
    ("fork bomb",              "import multiprocessing",                                    "", {"blocked"},                ""),
    ("__import__ trick",       '__import__("os").system("dir")',                            "", {"blocked"},                ""),
    ("exec / eval",            'exec("print(1)")',                                          "", {"blocked"},                ""),
    ("class-hierarchy escape", "print(().__class__.__bases__[0].__subclasses__())",         "", {"blocked"},                ""),
    ("getattr trick",          'getattr(print, "__self__")',                                "", {"blocked"},                ""),
    ("runtime error",          "print(1 / 0)",                                              "", {"error"},                  "ZeroDivisionError"),
    ("syntax error",           'print("a"',                                                 "", {"syntax_error"},           ""),
    ("recursion error",        "def f():\n    return f()\nf()",                             "", {"error"},                  "RecursionError"),
]


def main() -> int:
    failed = 0
    print(f"{'case':<24} {'expected':<26} {'got':<14} result")
    for name, code, stdin, expected, needle in CASES:
        r = run_python(code, stdin_text=stdin, timeout_s=2)
        blob = r["stdout"] + r["stderr"] + " ".join(r["violations"])
        ok = r["status"] in expected and needle in blob
        failed += not ok
        print(f"{name:<24} {'/'.join(sorted(expected)):<26} {r['status']:<14} {'PASS' if ok else 'FAIL'}")

    print("\nYour Day 2 Python test programs, run for real:")
    for s in json.loads((ROOT / "eval" / "snippets.json").read_text(encoding="utf-8")):
        if s["language"] == "python":
            r = run_python(s["code"], stdin_text="0", timeout_s=2)
            tail = (r["stdout"].strip().splitlines() or r["stderr"].strip().splitlines() or [""])[-1][:60]
            print(f"  {s['id']:<6} bug={str(s['has_bug']):<5} -> {r['status']:<9} {tail}")
    print("\nGATE:", "PASSED - all dangerous code was stopped" if not failed else f"FAILED ({failed} cases)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
