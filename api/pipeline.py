"""Orchestration. v1 (Day 1): prompt -> LLM -> streamed text.
LLM_PROVIDER=groq   (default, cloud, fast, needs GROQ_API_KEY)
LLM_PROVIDER=ollama (local/offline; used for the Day 5 offline demo)
Day 3 adds the sandbox, Day 4 adds RAG, Day 5 runs them in parallel."""
import json
import os
from typing import Iterator

import requests
from dotenv import load_dotenv

from api.prompts.templates import build_messages
from sandbox.runner import run_python                                       # [DAY3-SBX] ADDED import

load_dotenv()

PROVIDER = os.getenv("LLM_PROVIDER", "groq").lower()

GROQ_URL = "https://api.groq.com/openai/v1"
GROQ_MODEL = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")
GROQ_REASONING = os.getenv("GROQ_REASONING_EFFORT", "none")   # "none" = no slow thinking; "" = omit

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:4b")

# Day 2 (evaluation): second "analyst" model and an optional separate judge model
ANALYST_MODEL = os.getenv("ANALYST_MODEL") or ("qwen2.5-coder:3b" if PROVIDER == "ollama" else "")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "")      # empty = use the main model


class ThinkStripper:
    """Removes <think>...</think> blocks from a token stream (tags may be split across chunks)."""

    def __init__(self):
        self.buf, self.inside = "", False

    def feed(self, text: str) -> str:
        self.buf += text
        out = ""
        while True:
            if self.inside:
                i = self.buf.find("</think>")
                if i == -1:
                    self.buf = self.buf[-8:]
                    return out
                self.buf, self.inside = self.buf[i + 8:], False
            else:
                i = self.buf.find("<think>")
                if i == -1:
                    if len(self.buf) > 6:
                        out += self.buf[:-6]
                        self.buf = self.buf[-6:]
                    return out
                out += self.buf[:i]
                self.buf, self.inside = self.buf[i + 7:], True

    def flush(self) -> str:
        out = "" if self.inside else self.buf
        self.buf = ""
        return out


def _groq_headers() -> dict:
    return {"Authorization": f"Bearer {os.getenv('GROQ_API_KEY', '')}", "Content-Type": "application/json"}


def check_llm() -> dict:
    """Used by /health and the Streamlit sidebar."""
    if PROVIDER == "groq":
        if not os.getenv("GROQ_API_KEY"):
            return {"provider": "groq", "status": "down", "main_model_ready": False,
                    "error": "GROQ_API_KEY is not set (see .env.example)"}
        try:
            r = requests.get(f"{GROQ_URL}/models", headers=_groq_headers(), timeout=6)
            if r.status_code == 401:
                return {"provider": "groq", "status": "down", "main_model_ready": False,
                        "error": "Groq rejected the API key (401). Check GROQ_API_KEY."}
            r.raise_for_status()
            ids = [m["id"] for m in r.json().get("data", [])]
            return {"provider": "groq", "status": "up", "model": GROQ_MODEL,
                    "main_model_ready": GROQ_MODEL in ids,
                    "qwen_models_available": [i for i in ids if "qwen" in i]}
        except requests.RequestException as e:
            return {"provider": "groq", "status": "down", "main_model_ready": False, "error": str(e)}
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=3)
        r.raise_for_status()
        names = [m["name"] for m in r.json().get("models", [])]
        return {"provider": "ollama", "status": "up", "model": OLLAMA_MODEL,
                "main_model_ready": any(OLLAMA_MODEL in n for n in names), "models": names}
    except requests.RequestException as e:
        return {"provider": "ollama", "status": "down", "main_model_ready": False, "error": str(e)}


def _stream_groq(messages: list[dict], model: str | None = None,
                 temperature: float | None = None) -> Iterator[str]:   # [DAY3-FLOW] CHANGED (added temperature)
    if not os.getenv("GROQ_API_KEY"):
        yield "[ERROR] GROQ_API_KEY is not set. Copy .env.example to .env and paste your key."
        return
    model = model or GROQ_MODEL
    payload = {"model": model, "messages": messages, "stream": True,
               "temperature": 0.5 if temperature is None else temperature,   # [DAY3-FLOW] CHANGED (was: "temperature": 0.5)
               "max_completion_tokens": 3072}      # [DAY5-FLOW] CHANGED (was: 2048; room for the diagram)
    if GROQ_REASONING and model.startswith("qwen/"):   # other models reject this parameter
        payload["reasoning_effort"] = GROQ_REASONING
    stripper = ThinkStripper()
    try:
        with requests.post(f"{GROQ_URL}/chat/completions", headers=_groq_headers(),
                           json=payload, stream=True, timeout=(5, 120)) as r:
            if r.status_code == 401:
                yield "[ERROR] Groq rejected the API key (401). Check GROQ_API_KEY in .env."
                return
            if r.status_code == 429:
                yield "[ERROR] Groq rate limit reached (429). Wait a minute and try again."
                return
            if r.status_code >= 400:
                yield f"[ERROR] Groq returned {r.status_code}: {r.text[:300]}"
                return
            r.encoding = "utf-8"
            for raw in r.iter_lines(decode_unicode=True):
                if not raw or not raw.startswith("data:"):
                    continue
                data = raw[5:].strip()
                if data == "[DONE]":
                    break
                choices = json.loads(data).get("choices") or []
                delta = choices[0].get("delta", {}) if choices else {}
                piece = stripper.feed(delta.get("content") or "")
                if piece:
                    yield piece
        tail = stripper.flush()
        if tail:
            yield tail
    except requests.RequestException as e:
        yield f"\n\n[ERROR] Could not reach Groq (check internet): {e}"


def _stream_ollama(messages: list[dict], model: str | None = None,
                   temperature: float | None = None) -> Iterator[str]:   # [DAY3-FLOW] CHANGED (added temperature)
    model = model or OLLAMA_MODEL
    messages = [dict(m) for m in messages]
    payload = {"model": model, "messages": messages, "stream": True,
               "options": {"temperature": 0.3 if temperature is None else temperature,   # [DAY3-FLOW] CHANGED (was: 0.3)
                           "num_ctx": 4096}}
    if model.startswith("qwen3"):                  # thinking switches exist only on Qwen3
        messages[-1]["content"] += "\n/no_think"
        payload["think"] = False
    stripper = ThinkStripper()
    try:
        with requests.post(f"{OLLAMA_URL}/api/chat", json=payload, stream=True, timeout=(5, 300)) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line:
                    continue
                data = json.loads(line)
                piece = stripper.feed(data.get("message", {}).get("content", ""))
                if piece:
                    yield piece
                if data.get("done"):
                    break
        tail = stripper.flush()
        if tail:
            yield tail
    except requests.ConnectionError:
        yield "\n\n[ERROR] Cannot reach Ollama. Start it with `ollama serve`."
    except requests.HTTPError as e:
        yield f"\n\n[ERROR] Ollama error: {e}. Did you run `ollama pull {model}`?"


def stream_chat(messages: list[dict], model: str | None = None,
                temperature: float | None = None) -> Iterator[str]:     # [DAY3-FLOW] CHANGED (added temperature)
    """Stream any chat on the active provider. `model` overrides the default (used by Day 2 eval)."""
    return (_stream_groq(messages, model, temperature) if PROVIDER == "groq"      # [DAY3-FLOW] CHANGED (passes temperature)
            else _stream_ollama(messages, model, temperature))


def list_models() -> list[str]:
    """All model ids the active provider offers this key (Groq also lists speech/guard models)."""
    if PROVIDER == "groq":
        r = requests.get(f"{GROQ_URL}/models", headers=_groq_headers(), timeout=6)
        r.raise_for_status()
        return sorted(m["id"] for m in r.json().get("data", []))
    r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=3)
    r.raise_for_status()
    return sorted(m["name"] for m in r.json().get("models", []))


def complete(messages: list, model: str | None = None) -> str:          # [DAY5] ADDED: whole reply, not a stream
    text = "".join(stream_chat(messages, model=model, temperature=0.3))
    if "[ERROR]" in text:
        raise RuntimeError(text[text.index("[ERROR]"):])
    return text.strip()


# >>> [DAY3-SBX] ADDED (start)
def format_execution(r: dict) -> str:
    """Turn a sandbox result into the text block that is injected into the prompt."""
    parts = [f"Status: {r['status']}"]
    if r.get("note"):
        parts.append(r["note"])
    if r.get("violations"):
        parts.append("Not allowed: " + "; ".join(r["violations"]))
    if r.get("stdout"):
        parts.append("Program output (stdout):\n" + r["stdout"][:3000])
    elif r["status"] == "ok":
        parts.append("Program output (stdout): (nothing was printed)")
    if r.get("stderr"):
        parts.append("Error output (stderr):\n" + r["stderr"][:1500])
    return "\n".join(parts)


def sandbox_execution(code: str, code_language: str, stdin_text: str = ""):
    """Run the code if it is Python. Returns (result_dict | None, prompt_text). Java/C++ are not executed."""
    if code_language.lower() != "python":
        return None, ""
    result = run_python(code, stdin_text=stdin_text)
    return result, format_execution(result)
# <<< [DAY3-SBX] ADDED (end)


# >>> [DAY4-RAG] ADDED (start)
def rag_context(code: str, code_language: str, spoken_language: str, question: str = "", k: int = 3):
    """Retrieve the top-k glossary entries. Returns (hits, prompt_text). Never raises: if the index is
    not built yet or the embedding backend is down, the explanation still works without RAG."""
    try:
        from rag.retrieve import format_context, retrieve
        hits = retrieve(code, code_language, spoken_language, question, k=k)
        return hits, format_context(hits, spoken_language)
    except Exception as e:
        print(f"[RAG] skipped: {e}")
        return [], ""
# <<< [DAY4-RAG] ADDED (end)


def stream_explanation(code: str, code_language: str, spoken_language: str,
                       level: str = "beginner", question: str = "", notes: str = "",
                       execution: str = "",          # [DAY3-SBX] ADDED parameter
                       context: str = "",                       # [DAY4-RAG] ADDED parameter
                       visual: bool = False) -> Iterator[str]:  # [DAY5-FLOW] ADDED parameter
    return stream_chat(build_messages(code, code_language, spoken_language, level, question, notes,
                                      execution=execution, context=context,    # [DAY3-SBX][DAY4-RAG] CHANGED (passes both)
                                      visual=visual))                          # [DAY5-FLOW]
