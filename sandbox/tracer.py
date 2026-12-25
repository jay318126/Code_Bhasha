"""[DAY5-TRACE] NEW FILE - trace student code with the same safety rules as Day 3."""
import json

from sandbox.runner import run_python


def trace_python(code: str, stdin_text: str = "") -> dict:           # [DAY5-TRACE]
    r = run_python(code, stdin_text=stdin_text, trace=True)
    if r["status"] == "ok":
        try:
            return json.loads(r["stdout"])
        except ValueError:
            pass
    message = "; ".join(r["violations"]) or r["stderr"] or r["note"] or "Tracing failed."
    return {"steps": [], "output": "", "error": message}
