"""[DAY5-RAG] NEW FILE - retrieve -> translate -> explain at student level."""
from api import pipeline as P
from api.diagram import split_visual
from api.prompts.templates import SPOKEN, build_doc_messages, build_translate_messages
from rag import docs


def translate(text: str, language: str) -> str:                      # [DAY5-RAG] any language -> wanted language
    return P.complete(build_translate_messages(text, language))


def answer_from_documents(question: str, spoken: str, level: str) -> dict:   # [DAY5-RAG]
    if not docs.sources():
        return {"answer": "Upload a document first.", "passage": "", "sources": [], "dot": None}
    # the English copy of the question helps match English documents
    english = translate(question, "English")
    hits = docs.search(f"{question}\n{english}")
    original = "\n\n".join(h["text"] for h in hits)
    passage = translate(original, SPOKEN.get(spoken, "simple English"))
    answer, dot = split_visual(P.complete(build_doc_messages(passage, question, spoken, level)))
    return {"answer": answer, "passage": passage, "dot": dot, "sources": sorted({h["source"] for h in hits})}
