"""[DAY5-TEST] NEW FILE - offline test of Day 5 with a fake AI model (no key, no internet).
Run from the project root:  python eval/test_day5.py"""
import base64
import io
import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["EMBED_BACKEND"] = "hash"

from fastapi.testclient import TestClient  # needs: pip install httpx

from api import documents, main, voice
from api import pipeline as P
from rag import docs
from sandbox.tracer import trace_python

FLOW = '<diagram>{"nodes":[{"id":"a","type":"start","label":"தொடக்கம்"},{"id":"b","label":"loop \\"x\\""}],"edges":[{"from":"a","to":"b"}]}</diagram>'
P.stream_chat = lambda messages, model=None, temperature=None: iter(["விளக்கம் ", FLOW[:5], FLOW[5:]])
voice.speech_to_text = lambda audio, spoken: "hello"
voice.text_to_speech = lambda text, spoken: b"mp3"
docs.STORE = Path(tempfile.mkdtemp()) / "user_docs"              # never touch the real library
api = TestClient(main.app)


def tracer():  # [DAY5-TEST]
    r = trace_python("t = 0\nfor i in range(3):\n    t += i\nprint(t)")
    assert r["error"] is None and r["steps"][-1]["vars"]["t"] == "3" and r["output"] == "3\n", r
    assert trace_python("x = input()\nprint(x * 2)", "ab")["output"] == "abab\n"
    assert "not allowed" in trace_python("import os")["error"]
    assert "steps" in trace_python("while True:\n    pass")["error"]
    assert "ZeroDivisionError" in trace_python("1/0")["error"]
    assert "SyntaxError" in trace_python("for")["error"]


def samples():  # [DAY5-TEST] real files of each type
    import docx
    import openpyxl
    import pptx
    import xlwt
    from reportlab.pdfgen import canvas

    def saved(obj):
        b = io.BytesIO()
        obj.save(b)
        return b.getvalue()

    word = docx.Document()
    word.add_paragraph("Photosynthesis")
    book = openpyxl.Workbook()
    book.active.append(["Photosynthesis", 1])
    old = xlwt.Workbook()
    old.add_sheet("s").write(0, 0, "Photosynthesis")
    deck = pptx.Presentation()
    deck.slides.add_slide(deck.slide_layouts[0]).shapes.title.text = "Photosynthesis"
    pdf = io.BytesIO()
    page = canvas.Canvas(pdf)
    page.drawString(50, 700, "Photosynthesis")
    page.save()
    zipped = io.BytesIO()
    with zipfile.ZipFile(zipped, "w") as z:
        z.writestr("n.txt", "Photosynthesis")
    return {"a.docx": saved(word), "a.xlsx": saved(book), "a.xls": saved(old), "a.pptx": saved(deck),
            "a.pdf": pdf.getvalue(), "a.zip": zipped.getvalue(), "a.json": b'{"k":"Photosynthesis"}',
            "a.html": b"<style>x</style><h1>Photosynthesis</h1>", "a.csv": b"Photosynthesis,1",
            "a.txt": "Photosynthesis".encode("utf-16"), "a.md": b"# Photosynthesis",
            "a.xml": b"<a>Photosynthesis</a>"}


def loaders():  # [DAY5-TEST]
    for name, data in samples().items():
        assert "Photosynthesis" in documents.load_document(name, data), name
    scanned = io.BytesIO()
    from PIL import Image
    Image.new("RGB", (50, 50), "white").save(scanned, "PDF")
    assert documents.load_document("s.pdf", scanned.getvalue())          # goes to the vision model
    assert documents.load_document("p.png", b"\x89PNG")
    for name in ("a.doc", "a.exe"):
        try:
            documents.load_document(name, b"\x00\x01")
            raise AssertionError(name)
        except ValueError:
            pass


def routes():  # [DAY5-TEST]
    for name in ("big.txt", "a.txt", "a.txt"):                        # re-upload must not duplicate
        r = api.post("/documents", files={"file": (name, b"plants make food " * (3000 if name == "big.txt" else 1))})
        assert r.status_code == 200, r.text
    assert api.get("/documents").json() == ["a.txt", "big.txt"]
    assert sum(c["source"] == "a.txt" for c in docs._load()[0]) == 1
    ans = api.post("/ask", json={"question": "what do plants make?"}).json()
    assert ans["sources"] and ans["dot"].startswith("digraph") and "<diagram>" not in ans["answer"], ans
    api.delete("/documents")
    assert api.get("/documents").json() == []
    assert api.post("/documents", files={"file": ("a.doc", b"x")}).status_code == 400
    assert api.post("/transcribe", files={"file": ("q.wav", b"x")}).json() == {"text": "hello"}
    assert api.post("/speak", json={"text": "hi"}).content == b"mp3"
    r = api.post("/explain", json={"code": "print(2 + 3)", "run_code": True, "use_rag": True})
    assert json.loads(base64.b64decode(r.headers["X-Sandbox"]))["stdout"].strip() == "5"
    assert "X-RAG" in r.headers and "<diagram>" in r.text


if __name__ == "__main__":
    failed = 0
    for test in (tracer, loaders, routes):
        try:
            test()
            print("PASS", test.__name__)
        except Exception as e:
            failed += 1
            print("FAIL", test.__name__, type(e).__name__, str(e)[:600])
    sys.exit(failed)
