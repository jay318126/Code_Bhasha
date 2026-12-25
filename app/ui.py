"""Streamlit front end. Run from the project root:  streamlit run app/ui.py
Tags: [DAY1] original, [DAY3-SBX] sandbox, [DAY3-FLOW] flowchart, [DAY3-VOICE-PREP] voice prep, [DAY4-RAG] retrieval,
[DAY5] voice, documents, automatic flowchart, execution visualiser."""
import base64
import json
import os
import sys
from pathlib import Path

import requests
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))       # [DAY5] so the UI can import api/
from api.code_graph import code_flowchart                            # [DAY5-TRACE]
from api.diagram import split_visual                                 # [DAY5-FLOW]

API_URL = os.getenv("CODEBASHA_API", "http://localhost:8000")

SAMPLE = '''def factorial(n):
    result = 1
    for i in range(1, n + 1):
        result = result * i
    return result

print(factorial(5))'''

st.set_page_config(page_title="CodeBasha", page_icon="💬", layout="wide")
st.title("💬 CodeBasha – Learn code in your language")

with st.sidebar:
    st.header("Settings")
    spoken = st.selectbox("Explain in", ["Tamil", "Hindi", "Telugu", "English"])
    code_lang = st.selectbox("Code language", ["python", "java", "cpp"])
    level = st.radio("Level", ["beginner", "intermediate"], horizontal=True)
    run_code = st.checkbox("▶ Run code in safe sandbox (Python only)", value=True)      # [DAY3-SBX] ADDED
    use_rag = st.checkbox("📚 Use concept glossary (RAG)", value=True)                  # [DAY4-RAG] ADDED
    try:
        h = requests.get(f"{API_URL}/health", timeout=3).json()
        if h.get("main_model_ready"):
            st.success(f"Ready: {h.get('provider')} / {h.get('model')}")
        else:
            st.warning(f"Not ready: {h}")
    except requests.RequestException:
        st.error("API not running (start uvicorn)")

# >>> [DAY5] ADDED (start): shared helpers
def call(method, path, **kw):                                        # [DAY5] API call with a readable error
    try:
        r = requests.request(method, f"{API_URL}{path}", timeout=(5, 300), **kw)
        if r.ok:
            return r
        st.error(r.json().get("detail", r.text))
    except (requests.RequestException, ValueError) as e:
        st.error(f"Could not reach the API: {e}")
    return None


def question_box(label, key):                                        # [DAY5-VOICE] type it or say it
    audio = st.audio_input("🎤 Or speak your question", key=f"{key}_mic")
    if audio and st.session_state.get(f"{key}_audio") != audio.file_id:
        st.session_state[f"{key}_audio"] = audio.file_id
        r = call("post", "/transcribe", files={"file": ("q.wav", audio.getvalue())},
                 data={"spoken_language": spoken})
        if r:
            st.session_state[key] = r.json()["text"]
    return st.text_input(label, key=key)


def read_aloud(text, key):                                           # [DAY5-VOICE]
    if st.button("🔊 Read aloud", key=key):
        with st.spinner("Preparing audio..."):
            r = call("post", "/speak", json={"text": text, "spoken_language": spoken})
        if r:
            st.audio(r.content, format="audio/mp3", autoplay=True)


def show_diagram(dot, key):                                          # [DAY5-FLOW] appears by itself
    if dot:
        st.graphviz_chart(dot, width="stretch")
        st.download_button("Download flowchart (.gv)", dot, file_name="flowchart.gv", key=key)


def hide_diagram(stream, full):                                      # [DAY5-FLOW] keep the JSON off the screen
    shown = 0
    for piece in stream:
        full.append(piece)
        text = "".join(full)
        end = text.find("<diagram>")
        if end < 0:
            end = max(shown, len(text) - len("<diagram>"))
        if end > shown:
            yield text[shown:end]
            shown = end
    text = "".join(full)
    if "<diagram>" not in text and len(text) > shown:
        yield text[shown:]
# <<< [DAY5] ADDED (end)


explain_tab, docs_tab, trace_tab = st.tabs(["💻 Explain code", "📄 Ask my documents",        # [DAY5] ADDED
                                            "🔍 Execution visualiser"])
with explain_tab:
    code = st.text_area("Paste your code", value=SAMPLE, height=300)
    stdin_text = st.text_area("Program input (only if your code uses input())", height=68)   # [DAY3-SBX] ADDED
    question = question_box("Optional question (e.g. why is the loop starting at 1?)",
                            "question")                              # [DAY3-VOICE-PREP][DAY5-VOICE] CHANGED
    explain_clicked = st.button("Explain", type="primary", disabled=not code.strip())  # [DAY5-FLOW] CHANGED (flowchart button removed)
    result_area = st.container()


def open_stream(payload):
    r = requests.post(f"{API_URL}/explain", json=payload, stream=True, timeout=(5, 300))
    r.raise_for_status()
    r.encoding = "utf-8"
    return r


def chunks(r):
    for chunk in r.iter_content(chunk_size=None, decode_unicode=True):
        if chunk:
            yield chunk


def read_header(r, name):                                   # [DAY3-SBX] ADDED helper (also used by [DAY4-RAG])
    raw = r.headers.get(name)
    if not raw:
        return None
    try:
        return json.loads(base64.b64decode(raw))
    except Exception:
        return None


# >>> [DAY3-SBX] ADDED (start)
def show_sandbox(sb):
    icon = "✅" if sb["status"] == "ok" else "⚠️"
    with st.expander(f"{icon} Program output  (sandbox: {sb['status']}, {sb['duration_s']}s)", expanded=True):
        if sb.get("note"):
            st.caption(sb["note"])
        if sb.get("violations"):
            st.error("\n".join(sb["violations"]))
        if sb.get("stdout"):
            st.code(sb["stdout"], language="text")
        if sb.get("stderr"):
            st.code(sb["stderr"], language="text")
# <<< [DAY3-SBX] ADDED (end)


# >>> [DAY4-RAG] ADDED (start)
def show_rag(hits):
    with st.expander("📚 Concepts used from the glossary", expanded=False):
        for hit in hits:
            flag = "" if hit.get("reviewed") else "  _(draft – not yet reviewed)_"
            st.markdown(f"**{hit['term']}**{flag}  \n{hit['text']}")
# <<< [DAY4-RAG] ADDED (end)


def show_results():                                          # [DAY3-FLOW] ADDED (re-draws saved results)
    if st.session_state.get("last_sandbox"):
        show_sandbox(st.session_state["last_sandbox"])
    if st.session_state.get("last_rag"):
        show_rag(st.session_state["last_rag"])
    if st.session_state.get("last_explanation"):
        st.markdown(st.session_state["last_explanation"])
        show_diagram(st.session_state.get("last_dot"), "code_gv")        # [DAY5-FLOW]
        read_aloud(st.session_state["last_explanation"], "code_tts")     # [DAY5-VOICE]


with result_area:                                                    # [DAY5] CHANGED (results stay in the first tab)
    if explain_clicked:
        payload = {"code": code, "code_language": code_lang, "spoken_language": spoken, "level": level,
                   "question": question,
                   "run_code": run_code, "stdin_text": stdin_text,      # [DAY3-SBX] ADDED fields
                   "use_rag": use_rag}                                  # [DAY4-RAG] ADDED field
        for old in ("last_sandbox", "last_rag", "last_explanation", "last_dot"):   # [DAY5] clear old results
            st.session_state.pop(old, None)
        live = st.empty()
        try:
            with live.container():
                r = open_stream(payload)
                st.session_state["last_sandbox"] = read_header(r, "X-Sandbox")     # [DAY3-SBX]
                st.session_state["last_rag"] = read_header(r, "X-RAG")             # [DAY4-RAG]
                full = []
                st.write_stream(hide_diagram(chunks(r), full))                     # [DAY5-FLOW]
            text, dot = split_visual("".join(full))                                # [DAY5-FLOW]
            st.session_state["last_explanation"], st.session_state["last_dot"] = text, dot
        except requests.RequestException as e:
            st.error(f"Could not reach the API: {e}")
        live.empty()
        if run_code and code_lang != "python":
            st.info("The sandbox runs Python only, so Java/C++ are explained without running them.")
    show_results()

# >>> [DAY5-DOCS][DAY5-RAG] ADDED (start)
with docs_tab:
    files = st.file_uploader("PDF, Word, Excel, PowerPoint, images, JSON, HTML, CSV, text, zip",
                             accept_multiple_files=True)
    if st.button("Add to my library", disabled=not files):
        for f in files:
            with st.spinner(f"Reading {f.name}..."):
                r = call("post", "/documents", files={"file": (f.name, f.getvalue())})
            if r:
                st.success(f"{f.name}: stored {r.json()['chunks']} parts")
    if st.button("Clear library"):
        call("delete", "/documents")
    stored = call("get", "/documents")
    if stored and stored.json():
        st.caption("In your library: " + ", ".join(stored.json()))
    doc_question = question_box("Ask about your documents", "doc_question")
    if st.button("Ask", disabled=not doc_question):
        with st.spinner("Searching and explaining..."):
            r = call("post", "/ask", json={"question": doc_question, "spoken_language": spoken, "level": level})
        if r:
            st.session_state["doc_answer"] = r.json()
    ans = st.session_state.get("doc_answer")
    if ans:
        st.markdown(ans["answer"])
        show_diagram(ans["dot"], "doc_gv")                           # [DAY5-FLOW]
        read_aloud(ans["answer"], "doc_tts")                         # [DAY5-VOICE]
        with st.expander("Retrieved passage: " + ", ".join(ans["sources"])):
            st.text(ans["passage"])
# <<< [DAY5-DOCS][DAY5-RAG] ADDED (end)

# >>> [DAY5-TRACE] ADDED (start)
with trace_tab:
    st.caption("Uses the Python code and input from the first tab. Values come from Python itself, not the AI.")
    if st.button("Run step by step", disabled=code_lang != "python" or not code.strip()):
        r = call("post", "/trace", json={"code": code, "stdin_text": stdin_text})
        if r:
            st.session_state["trace"] = (code, r.json())
            st.session_state.pop("trace_step", None)
    if "trace" in st.session_state:
        source, result = st.session_state["trace"]
        steps, line = result["steps"], None
        if result["error"]:
            st.error(result["error"])
        if steps:
            i = st.slider("Step", 1, len(steps), key="trace_step") - 1 if len(steps) > 1 else 0
            step = steps[i]
            line = step["line"]
            verb = "Returning at" if step["event"] == "return" else "About to run"
            st.write(f"{verb} line {line} in `{step['func']}`")
            before = next((s["vars"] for s in reversed(steps[:i]) if s["func"] == step["func"]), {})
            st.table([{"variable": k, "value": v, "changed": "●" if before.get(k) != v else ""}
                      for k, v in step["vars"].items()])
            st.code(result["output"][:step["out"]] or "(nothing printed yet)", language="text")
        try:
            st.graphviz_chart(code_flowchart(source, line), width="stretch")
        except SyntaxError:
            pass
# <<< [DAY5-TRACE] ADDED (end)
