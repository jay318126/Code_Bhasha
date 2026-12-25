# CodeBasha
A multilingual AI code tutor (Tamil, Hindi, Telugu, English).

## Run (Windows, from this folder)
    pip install -r requirements.txt
    copy .env.example .env          (skip if you copy your old .env here)
    uvicorn api.main:app --reload --port 8000      (terminal 1)
    streamlit run app/ui.py                        (terminal 2)

## Test
    pip install httpx
    python eval/test_day5.py
    python eval/test_sandbox.py

## Limits
- Run locally only: the sandbox is not safe for a public server.
- Text to speech needs internet. Offline voice output is not implemented.
- Old .doc and .ppt files are not read. Scanned PDFs: first 5 pages only.
- Uploaded document text is stored in rag/index/ on your computer and sent to Groq when you ask.
