"""Streamlit front end. Run from the project root:  streamlit run app/ui.py
Tags: [DAY1] original, [DAY3-SBX] sandbox, [DAY3-FLOW] flowchart, [DAY3-VOICE-PREP] voice prep, [DAY4-RAG] retrieval."""
import base64
import json
import os

import requests
import streamlit as st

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

code = st.text_area("Paste your code", value=SAMPLE, height=300)
stdin_text = st.text_area("Program input (only if your code uses input())", height=68)   # [DAY3-SBX] ADDED
question = st.text_input("Optional question (e.g. why is the loop starting at 1?)",
                         key="question")      # [DAY3-VOICE-PREP] CHANGED (added key= so speech-to-text can fill this box later)

col_a, col_b = st.columns(2)                                                         # [DAY3-FLOW] ADDED (two buttons side by side)
explain_clicked = col_a.button("Explain", type="primary", disabled=not code.strip())  # [DAY3-FLOW] CHANGED (was st.button)
flow_clicked = col_b.button("🖼️ Show flowchart", disabled=not code.strip())          # [DAY3-FLOW] ADDED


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


def show_results():                                         # [DAY3-FLOW] ADDED (re-draws saved results after any button click)
    if st.session_state.get("last_sandbox"):
        show_sandbox(st.session_state["last_sandbox"])
    if st.session_state.get("last_rag"):
        show_rag(st.session_state["last_rag"])
    if st.session_state.get("last_explanation"):
        st.markdown(st.session_state["last_explanation"])


if explain_clicked:
    payload = {"code": code, "code_language": code_lang, "spoken_language": spoken, "level": level,
               "question": question,
               "run_code": run_code, "stdin_text": stdin_text,      # [DAY3-SBX] ADDED fields
               "use_rag": use_rag}                                  # [DAY4-RAG] ADDED field
    try:
        r = open_stream(payload)
        sb, rag_hits = read_header(r, "X-Sandbox"), read_header(r, "X-RAG")   # [DAY3-SBX][DAY4-RAG] ADDED
        st.session_state["last_sandbox"], st.session_state["last_rag"] = sb, rag_hits
        if sb:
            show_sandbox(sb)
        elif run_code and code_lang != "python":
            st.info("The sandbox runs Python only, so Java/C++ are explained without running them.")
        if rag_hits:
            show_rag(rag_hits)
        text = st.write_stream(chunks(r))
        st.session_state["last_explanation"] = text          # [DAY3-VOICE-PREP] ADDED (text-to-speech will read this later)
    except requests.RequestException as e:
        st.error(f"Could not reach the API: {e}")
else:
    show_results()                                          # [DAY3-FLOW] ADDED

# >>> [DAY3-FLOW] ADDED (start)
if flow_clicked:
    with st.spinner("Drawing the flowchart..."):
        try:
            resp = requests.post(f"{API_URL}/flowchart", timeout=180,
                                 json={"code": code, "code_language": code_lang, "spoken_language": spoken}).json()
            st.session_state["flow_dot"] = resp.get("dot") if resp.get("ok") else None
            if not resp.get("ok"):
                st.error(resp.get("error", "Flowchart failed"))
        except (requests.RequestException, ValueError) as e:
            st.error(f"Could not reach the API: {e}")
if st.session_state.get("flow_dot"):
    st.subheader("🖼️ Code flow")
    st.graphviz_chart(st.session_state["flow_dot"], use_container_width=True)
    st.download_button("Download flowchart (.gv)", st.session_state["flow_dot"], file_name="flowchart.gv")
# <<< [DAY3-FLOW] ADDED (end)
