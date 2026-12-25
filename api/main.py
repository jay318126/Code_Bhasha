"""FastAPI routes. Run from the project root:  uvicorn api.main:app --reload --port 8000
Tags: [DAY1] original, [DAY3-SBX] sandbox, [DAY3-FLOW] flowchart, [DAY4-RAG] retrieval."""
import asyncio                                                   # [DAY5-PARALLEL]
import base64
import json

from fastapi import FastAPI, File, Form, HTTPException, UploadFile      # [DAY5] CHANGED
from fastapi.responses import Response, StreamingResponse            # [DAY5] CHANGED
from pydantic import BaseModel, Field

from api.pipeline import check_llm, stream_explanation
from api.pipeline import rag_context, sandbox_execution        # [DAY3-SBX][DAY4-RAG] ADDED import
from api.diagram import generate_flowchart                      # [DAY3-FLOW] ADDED import
from api import doc_qa, documents, voice                        # [DAY5] ADDED
from rag import docs                                            # [DAY5-RAG]
from sandbox.tracer import trace_python                         # [DAY5-TRACE]

app = FastAPI(title="CodeBasha API", version="0.2")             # [DAY3-SBX] CHANGED (was version="0.1")


class ExplainRequest(BaseModel):
    code: str = Field(..., min_length=1, max_length=8000)
    code_language: str = "python"          # python | java | cpp
    spoken_language: str = "Tamil"         # Tamil | Hindi | Telugu | English
    level: str = "beginner"                # beginner | intermediate
    question: str = ""
    run_code: bool = False                 # [DAY3-SBX] ADDED field - run Python in the sandbox first
    stdin_text: str = Field("", max_length=2000)   # [DAY3-SBX] ADDED field - text for input()
    use_rag: bool = False                  # [DAY4-RAG] ADDED field - inject glossary entries
    visual: bool = True                    # [DAY5-FLOW] ADDED field - automatic flowchart


# >>> [DAY3-FLOW] ADDED (start)
class FlowchartRequest(BaseModel):
    code: str = Field(..., min_length=1, max_length=8000)
    code_language: str = "python"
    spoken_language: str = "Tamil"
# <<< [DAY3-FLOW] ADDED (end)


def _b64(obj) -> str:                                          # [DAY3-SBX] ADDED helper (HTTP headers must be ASCII)
    return base64.b64encode(json.dumps(obj, ensure_ascii=True).encode("ascii")).decode("ascii")


@app.get("/health")
def health():
    return check_llm()


@app.post("/explain")
async def explain(                    # [DAY5-PARALLEL] CHANGED (was: def)
        req: ExplainRequest):
    execution_text, context_text, headers = "", "", {}          # [DAY3-SBX] ADDED

    # >>> [DAY5-PARALLEL] CHANGED (start): sandbox and glossary search now run at the same time
    async def run_sandbox():
        if not req.run_code:
            return None, ""
        return await asyncio.to_thread(sandbox_execution, req.code, req.code_language, req.stdin_text)

    async def run_rag():
        if not req.use_rag:
            return [], ""
        return await asyncio.to_thread(rag_context, req.code, req.code_language, req.spoken_language, req.question)

    (result, execution_text), (hits, context_text) = await asyncio.gather(run_sandbox(), run_rag())
    if result is not None:                                               # [DAY3-SBX]
        trimmed = {**result, "stdout": result["stdout"][:2000], "stderr": result["stderr"][:1000]}
        headers["X-Sandbox"] = _b64(trimmed)
    if hits:                                                             # [DAY4-RAG]
        headers["X-RAG"] = _b64([{"id": h["id"], "term": h["term"], "score": h["score"],
                                  "text": h["text"][:400], "reviewed": h["reviewed"]} for h in hits])
    # <<< [DAY5-PARALLEL] CHANGED (end)

    gen = stream_explanation(req.code, req.code_language, req.spoken_language, req.level, req.question,
                             execution=execution_text, context=context_text,   # [DAY3-SBX][DAY4-RAG] CHANGED (added 2 args)
                             visual=req.visual)                                # [DAY5-FLOW]
    return StreamingResponse(gen, media_type="text/plain; charset=utf-8",
                             headers=headers)                                  # [DAY3-SBX] CHANGED (added headers=)


# >>> [DAY3-FLOW] ADDED (start)
@app.post("/flowchart")
def flowchart(req: FlowchartRequest):
    return generate_flowchart(req.code, req.code_language, req.spoken_language)
# <<< [DAY3-FLOW] ADDED (end)


# >>> [DAY5] ADDED (start): documents, voice and execution visualiser routes
class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    spoken_language: str = "Tamil"
    level: str = "beginner"


class SpeakRequest(BaseModel):
    text: str = Field(..., min_length=1)
    spoken_language: str = "Tamil"


class TraceRequest(BaseModel):
    code: str = Field(..., min_length=1, max_length=8000)
    stdin_text: str = Field("", max_length=2000)


def _safe(work, *args):                                       # [DAY5] turns failures into a readable message
    try:
        return work(*args)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/documents")                                       # [DAY5-DOCS][DAY5-RAG]
def upload_document(file: UploadFile = File(...)):
    text = _safe(documents.load_document, file.filename, file.file.read())
    return {"chunks": _safe(docs.add_document, file.filename, text)}


@app.get("/documents")                                        # [DAY5-RAG]
def list_documents():
    return docs.sources()


@app.delete("/documents")                                     # [DAY5-RAG]
def clear_documents():
    docs.clear()
    return {"ok": True}


@app.post("/ask")                                             # [DAY5-RAG]
def ask(req: AskRequest):
    return _safe(doc_qa.answer_from_documents, req.question, req.spoken_language, req.level)


@app.post("/transcribe")                                      # [DAY5-VOICE]
def transcribe(file: UploadFile = File(...), spoken_language: str = Form("Tamil")):
    return {"text": _safe(voice.speech_to_text, file.file.read(), spoken_language)}


@app.post("/speak")                                           # [DAY5-VOICE]
def speak(req: SpeakRequest):
    return Response(_safe(voice.text_to_speech, req.text, req.spoken_language), media_type="audio/mpeg")


@app.post("/trace")                                           # [DAY5-TRACE]
def trace(req: TraceRequest):
    return trace_python(req.code, req.stdin_text)
# <<< [DAY5] ADDED (end)
