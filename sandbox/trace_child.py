"""[DAY5-TRACE] NEW FILE - runs inside the sandbox: records real variable values with sys.settrace."""
import contextlib
import io
import json
import sys
import types

MAX_STEPS = 300


class StepLimit(BaseException):  # [DAY5-TRACE] "except Exception" in student code cannot swallow it
    pass


def safe(value):  # [DAY5-TRACE]
    try:
        return repr(value)[:80]
    except Exception:
        return "<unprintable>"


def main():  # [DAY5-TRACE]
    with open("student.py", encoding="utf-8") as f:
        code = f.read()
    steps, out, error = [], io.StringIO(), None

    def tracer(frame, event, arg):  # [DAY5-TRACE] called by Python before every line
        if frame.f_code.co_filename != "<student>":
            return None
        if event in ("line", "return"):
            if len(steps) >= MAX_STEPS:
                raise StepLimit()
            shown = [(k, v) for k, v in frame.f_locals.items() if not k.startswith(("__", "."))
                     and not isinstance(v, (types.ModuleType, types.FunctionType, type))]
            steps.append({"line": frame.f_lineno, "event": event, "func": frame.f_code.co_name,
                          "vars": {k: safe(v) for k, v in shown[:20]}, "out": len(out.getvalue())})
        return tracer

    try:
        compiled = compile(code, "<student>", "exec")
        with contextlib.redirect_stdout(out):
            sys.settrace(tracer)
            try:
                exec(compiled, {"__name__": "__main__"})
            finally:
                sys.settrace(None)
    except StepLimit:
        error = f"Stopped after {MAX_STEPS} steps (long or infinite loop)."
    except BaseException as e:
        error = f"{type(e).__name__}: {e}"
    print(json.dumps({"steps": steps, "output": out.getvalue()[:20000], "error": error}))


main()
