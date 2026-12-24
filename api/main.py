"""FastAPI routes. Run from the project root:  uvicorn api.main:app --reload --port 8000
Tags: [DAY1] original, [DAY3-SBX] sandbox, [DAY3-FLOW] flowchart, [DAY4-RAG] retrieval."""
import base64
import json

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from api.pipeline import check_llm, stream_explanation
from api.pipeline import rag_context, sandbox_execution        # [DAY3-SBX][DAY4-RAG] ADDED import
from api.diagram import generate_flowchart                      # [DAY3-FLOW] ADDED import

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
def explain(req: ExplainRequest):
    execution_text, context_text, headers = "", "", {}          # [DAY3-SBX] ADDED

    # >>> [DAY3-SBX] ADDED (start): run first, so the REAL output goes into the prompt
    if req.run_code:
        result, execution_text = sandbox_execution(req.code, req.code_language, req.stdin_text)
        if result is not None:
            trimmed = {**result, "stdout": result["stdout"][:4000], "stderr": result["stderr"][:2000]}
            headers["X-Sandbox"] = _b64(trimmed)
    # <<< [DAY3-SBX] ADDED (end)

    # >>> [DAY4-RAG] ADDED (start): retrieve glossary entries for the prompt
    if req.use_rag:
        hits, context_text = rag_context(req.code, req.code_language, req.spoken_language, req.question)
        if hits:
            headers["X-RAG"] = _b64([{"id": h["id"], "term": h["term"], "score": h["score"],
                                      "text": h["text"][:400], "reviewed": h["reviewed"]} for h in hits])
    # <<< [DAY4-RAG] ADDED (end)

    gen = stream_explanation(req.code, req.code_language, req.spoken_language, req.level, req.question,
                             execution=execution_text, context=context_text)   # [DAY3-SBX][DAY4-RAG] CHANGED (added 2 args)
    return StreamingResponse(gen, media_type="text/plain; charset=utf-8",
                             headers=headers)                                  # [DAY3-SBX] CHANGED (added headers=)


# >>> [DAY3-FLOW] ADDED (start)
@app.post("/flowchart")
def flowchart(req: FlowchartRequest):
    return generate_flowchart(req.code, req.code_language, req.spoken_language)
# <<< [DAY3-FLOW] ADDED (end)
