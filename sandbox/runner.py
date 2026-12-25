"""[DAY3-SBX] NEW FILE - safe execution of student Python code.

Defence in depth, three layers:
  1. AST check   - refuse code that imports non-allowed modules or touches dangerous builtins.
  2. Subprocess  - runs in a fresh Python (-I isolated mode) in a throw-away temp folder with a
                   minimal environment (your GROQ_API_KEY is NOT passed to it) and a hard timeout.
  3. Limits      - memory (parent polls RSS; on Linux/macOS the OS also enforces RLIMIT_AS), output
                   size, CPU time, and no file writes (RLIMIT_FSIZE on Linux/macOS).

HONEST LIMIT: this protects a student's own laptop from accidents and common tricks. It is NOT a
security boundary against a determined attacker. If you ever host CodeBasha publicly, run this
inside Docker/gVisor/nsjail instead. Only Python is executed; Java/C++ need javac/g++ and are skipped.
"""
from __future__ import annotations

import ast
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

import psutil

TIMEOUT_S = 5.0
MEMORY_LIMIT_MB = 256
MAX_OUTPUT_BYTES = 64 * 1024
MAX_CODE_CHARS = 8000
MAX_STDIN_CHARS = 2000

# Allow-list: anything not listed here cannot be imported (os, sys, subprocess, socket, pathlib, ...).
ALLOWED_MODULES = {
    "math", "cmath", "random", "itertools", "functools", "collections", "string", "re",
    "datetime", "time", "json", "statistics", "decimal", "fractions", "typing", "dataclasses",
    "enum", "heapq", "bisect", "copy", "operator", "textwrap", "abc", "numbers", "array",
}
BLOCKED_NAMES = {
    "open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "getattr",
    "setattr", "delattr", "breakpoint", "exit", "quit", "help", "__builtins__", "__loader__", "__spec__",
}
BLOCKED_ATTRS = {
    "__class__", "__bases__", "__base__", "__subclasses__", "__mro__", "__globals__", "__builtins__",
    "__code__", "__closure__", "__dict__", "__import__", "__loader__", "__spec__",
    "__getattribute__", "__reduce__", "__reduce_ex__", "__self__", "__func__",
    "gi_frame", "gi_code", "cr_frame", "ag_frame", "f_globals", "f_locals", "f_builtins",
    "f_back", "tb_frame", "co_consts", "co_code",
}

NOTES = {
    "timeout": "The program did not finish in time and was stopped (possible infinite loop or very slow code).",
    "memory": "The program used too much memory and was stopped.",
    "output_limit": "The program printed far too much output and was stopped.",
    "blocked": "The sandbox refused to run this code because it uses features that are not allowed here.",
    "syntax_error": "Python could not read this code (syntax error), so it was not run.",
    "error": "The program crashed with an error.",
    "ok": "",
}


def find_violations(tree: ast.AST) -> list[str]:
    found: list[str] = []

    def check_module(name: str, line) -> None:
        if name.split(".")[0] not in ALLOWED_MODULES:
            found.append(f"line {line}: importing '{name}' is not allowed in the sandbox")

    for node in ast.walk(tree):
        line = getattr(node, "lineno", "?")
        if isinstance(node, ast.Import):
            for alias in node.names:
                check_module(alias.name, line)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                found.append(f"line {line}: relative imports are not allowed")
            else:
                check_module(node.module or "", line)
        elif isinstance(node, ast.Name) and node.id in BLOCKED_NAMES:
            found.append(f"line {line}: '{node.id}' is not allowed in the sandbox")
        elif isinstance(node, ast.Attribute) and node.attr in BLOCKED_ATTRS:
            found.append(f"line {line}: access to '.{node.attr}' is not allowed in the sandbox")
    return list(dict.fromkeys(found))          # de-duplicate, keep order


class _Capture:
    def __init__(self, limit: int):
        self.buf, self.limit, self.overflow = bytearray(), limit, False


def _pump(stream, cap: _Capture) -> None:
    try:
        while True:
            chunk = stream.read1(8192) if hasattr(stream, "read1") else stream.read(8192)
            if not chunk:
                break
            room = cap.limit - len(cap.buf)
            if room > 0:
                cap.buf += chunk[:room]
            if len(chunk) > room:
                cap.overflow = True
    except (OSError, ValueError):
        pass


def _posix_limits(memory_mb: int, cpu_s: float):
    def apply():
        import resource
        for name, value in (("RLIMIT_AS", memory_mb * 2 * 1024 * 1024),
                            ("RLIMIT_CPU", int(cpu_s) + 1),
                            ("RLIMIT_FSIZE", 0), ("RLIMIT_CORE", 0)):
            try:
                resource.setrlimit(getattr(resource, name), (value, value))
            except (ValueError, OSError):      # e.g. macOS does not support RLIMIT_AS
                pass
    return apply


def _result(status: str, **extra) -> dict:
    base = {"status": status, "note": NOTES.get(status, ""), "stdout": "", "stderr": "",
            "exit_code": None, "duration_s": 0.0, "violations": [], "output_truncated": False}
    base.update(extra)
    return base


def run_python(code: str, stdin_text: str = "", timeout_s: float = TIMEOUT_S,
               memory_mb: int = MEMORY_LIMIT_MB, use_rlimit: bool = True,
               trace: bool = False) -> dict:   # [DAY5-TRACE] ADDED parameter
    """Run Python source safely. Always returns a dict (never raises)."""
    t0 = time.perf_counter()
    code = code.replace("\r\n", "\n")
    if not code.strip():
        return _result("error", stderr="No code to run.")
    if len(code) > MAX_CODE_CHARS:
        return _result("blocked", violations=[f"code is longer than {MAX_CODE_CHARS} characters"])
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return _result("syntax_error", stderr=f"SyntaxError: {e.msg} (line {e.lineno})")
    violations = find_violations(tree)
    if violations:
        return _result("blocked", violations=violations)

    tmpdir = tempfile.mkdtemp(prefix="codebasha_")
    try:
        script = os.path.join(tmpdir, "main.py")
        with open(script, "w", encoding="utf-8") as f:
            f.write(code)
        if trace:                                             # [DAY5-TRACE] ADDED: run the tracer around the code
            os.replace(script, os.path.join(tmpdir, "student.py"))
            shutil.copy(os.path.join(os.path.dirname(os.path.abspath(__file__)), "trace_child.py"), script)
        out_limit = 1024 * 1024 if trace else MAX_OUTPUT_BYTES   # [DAY5-TRACE] traces are larger than output

        kwargs: dict = {}
        if os.name == "posix":
            kwargs["start_new_session"] = True
            if use_rlimit:
                kwargs["preexec_fn"] = _posix_limits(memory_mb, timeout_s)
        else:
            kwargs["creationflags"] = 0x08000000          # CREATE_NO_WINDOW
        env = {k: v for k, v in os.environ.items() if k in ("SYSTEMROOT", "PATH", "LD_LIBRARY_PATH")}

        proc = subprocess.Popen(
            [sys.executable, "-I", "-X", "utf8", "-B", "main.py"],
            cwd=tmpdir, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, **kwargs)

        out_cap, err_cap = _Capture(out_limit), _Capture(MAX_OUTPUT_BYTES // 4)
        threads = [threading.Thread(target=_pump, args=(proc.stdout, out_cap), daemon=True),
                   threading.Thread(target=_pump, args=(proc.stderr, err_cap), daemon=True)]
        for t in threads:
            t.start()
        try:
            if stdin_text:
                proc.stdin.write(stdin_text[:MAX_STDIN_CHARS].encode("utf-8"))
            proc.stdin.close()
        except OSError:
            pass

        try:
            watcher = psutil.Process(proc.pid)
        except psutil.Error:
            watcher = None
        killed = None
        limit_bytes = memory_mb * 1024 * 1024
        while proc.poll() is None:
            if time.perf_counter() - t0 > timeout_s:
                killed = "timeout"
            elif out_cap.overflow or err_cap.overflow:
                killed = "output_limit"
            elif watcher is not None:
                try:
                    mi = watcher.memory_info()
                    used = mi.rss if os.name == "posix" else max(mi.rss, mi.vms)   # vms = private bytes on Windows
                    if used > limit_bytes:
                        killed = "memory"
                except psutil.Error:
                    pass
            if killed:
                try:
                    proc.kill()
                except OSError:
                    pass
                break
            time.sleep(0.02)
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass
        for t in threads:
            t.join(timeout=1)

        out = bytes(out_cap.buf).decode("utf-8", "replace")
        err = bytes(err_cap.buf).decode("utf-8", "replace").replace(script, "main.py").replace(tmpdir, "")
        code_ = proc.returncode
        if killed:
            status = killed
        elif code_ == 0:
            status = "ok"
        elif "MemoryError" in err:
            status = "memory"
        elif hasattr(signal, "SIGXCPU") and code_ == -int(signal.SIGXCPU):
            status = "timeout"
        else:
            status = "error"
        return _result(status, stdout=out, stderr=err[-2000:], exit_code=code_,
                       duration_s=round(time.perf_counter() - t0, 2),
                       output_truncated=out_cap.overflow or err_cap.overflow)
    except Exception as e:                                  # never let a sandbox bug crash the API
        return _result("error", stderr=f"Sandbox failure: {e}", duration_s=round(time.perf_counter() - t0, 2))
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
