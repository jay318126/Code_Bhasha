# CodeBasha - what changed on which day

Every changed line in the code carries a tag in a comment. Search the project for a tag to find the change.
Blocks are wrapped in `# >>> [TAG] ADDED (start)` ... `# <<< [TAG] ADDED (end)`.
Single lines end with `# [TAG] ADDED` or `# [TAG] CHANGED (was: ...)`.

| Tag | Meaning |
| --- | --- |
| `[DAY1]` | original MVP (not tagged line by line) |
| `[DAY2]` | evaluation harness + two-model chain |
| `[DAY3-SBX]` | Day 3 - safe code sandbox |
| `[DAY3-FLOW]` | Day 3 - code flowchart ("image") feature |
| `[DAY3-VOICE-PREP]` | Day 3 - 3 tiny hooks so speech-to-text / text-to-speech can be added later |
| `[DAY4-RAG]` | Day 4 - glossary retrieval (RAG) |
| `[DAY4-EVAL]` | Day 4 - evaluation additions for sandbox / RAG |

## New files
| File | Day | Purpose |
| --- | --- | --- |
| `sandbox/runner.py` | 3 | AST allow-list + isolated subprocess, timeout, memory and output limits |
| `api/diagram.py` | 3 | LLM -> JSON graph -> validated Graphviz DOT |
| `eval/test_sandbox.py` | 3 | Day 3 exit-gate test |
| `rag/embed.py` | 4 | embedding backends: ollama (BGE-M3), bge, hash |
| `rag/build_index.py` | 4 | builds rag/index (FAISS IndexFlatIP) |
| `rag/retrieve.py` | 4 | hybrid search: similarity + weighted triggers |
| `rag/draft_glossary.py` | 4 | LLM drafts missing Tamil/Hindi/Telugu text; exports review sheets |
| `rag/data/glossary.json` | 4 | 100 concepts; 30 with Tamil/Hindi/Telugu text; ALL need native-speaker review |
| `eval/retrieval_eval.py` | 4 | recall@3 / recall@5 of the search |
| `CHANGELOG.md` | 3-4 | this file |

## Changes inside existing files
| File | Tag | Where | Change |
| --- | --- | --- | --- |
| `api/prompts/templates.py` | DAY3-VOICE-PREP | below `SPOKEN` | added `LOCALES` (ta-IN, hi-IN, te-IN, en-IN) |
| | DAY3-SBX | below `SYSTEM_TEMPLATE` | `NOTES_RULE` no longer has a hard-coded "6."; added `EXECUTION_RULE` |
| | DAY4-RAG | below `EXECUTION_RULE` | added `CONTEXT_RULE` |
| | DAY3-SBX, DAY4-RAG | `build_messages()` | new params `execution`, `context`; extra rules numbered 6, 7, 8 only when used; `<run_result>` and `<reference>` blocks added to the user message |
| | DAY3-FLOW | end of file | added `FLOWCHART_SYSTEM`, `build_flowchart_messages()` |
| `api/pipeline.py` | DAY3-SBX | imports | `from sandbox.runner import run_python` |
| | DAY3-FLOW | `_stream_groq`, `_stream_ollama`, `stream_chat` | optional `temperature` argument (JSON needs a low one) |
| | DAY3-SBX | before `stream_explanation` | added `format_execution()`, `sandbox_execution()` |
| | DAY4-RAG | before `stream_explanation` | added `rag_context()` (never raises; no index = no RAG) |
| | DAY3-SBX, DAY4-RAG | `stream_explanation()` | new params `execution`, `context` passed to `build_messages` |
| `api/main.py` | DAY3-SBX | imports, `ExplainRequest`, `explain()` | fields `run_code`, `stdin_text`; runs sandbox first; result sent in header `X-Sandbox` |
| | DAY4-RAG | `ExplainRequest`, `explain()` | field `use_rag`; hits sent in header `X-RAG` |
| | DAY3-FLOW | imports, new model, new route | `POST /flowchart` |
| `app/ui.py` | DAY3-SBX | sidebar, input area, `show_sandbox()` | sandbox checkbox, program-input box, output panel |
| | DAY4-RAG | sidebar, `show_rag()` | glossary checkbox, "Concepts used" panel |
| | DAY3-FLOW | buttons, bottom of file | "Show flowchart" button, `st.graphviz_chart`, .gv download |
| | DAY3-VOICE-PREP | question box, after streaming | `key="question"` (speech-to-text can fill it); explanation saved in `st.session_state["last_explanation"]` (text-to-speech reads it) |
| `eval/run_eval.py` | DAY4-EVAL | `run_config()`, `--configs` | new configs `sandbox`, `rag`, `full` |
| `eval/snippets.json` | DAY4-EVAL | every snippet | new key `rag_expect` (expected glossary ids) |
| `requirements.txt` | DAY3-SBX, DAY4-RAG | - | psutil now required; added numpy, faiss-cpu |
| `.env.example`, `.gitignore` | DAY4-RAG | bottom | `EMBED_BACKEND`, `OLLAMA_EMBED_MODEL`; ignore `rag/index/` |

## Day 1 and Day 2 files with NO change
`api/__init__.py`, `api/prompts/__init__.py`, `eval/benchmark_hw.py`, and the Day 2 metric/judge/summary code in `eval/run_eval.py`.

## Day 5
Search for `[DAY5` to find every change. Tags: `[DAY5-VOICE]`, `[DAY5-DOCS]`, `[DAY5-RAG]`,
`[DAY5-FLOW]`, `[DAY5-TRACE]`, `[DAY5-PARALLEL]`, `[DAY5-FIX]`, `[DAY5-TEST]`.

| File | New or changed | What |
| --- | --- | --- |
| `api/voice.py` | new | speech to text (Groq Whisper or local), text to speech (gTTS) |
| `api/documents.py` | new | loaders for documents and images |
| `rag/docs.py` | new | vector store and retriever for uploaded files |
| `api/doc_qa.py` | new | retrieve, translate, explain |
| `sandbox/tracer.py`, `trace_child.py` | new | real `sys.settrace` execution trace |
| `api/code_graph.py` | new | flowchart from the syntax tree, current line highlighted |
| `eval/test_day5.py` | new | offline test |
| `sandbox/runner.py` | changed | `trace` option |
| `api/prompts/templates.py` | changed | automatic diagram rule; document, translation and speech prompts |
| `api/diagram.py` | changed | `split_visual()` |
| `api/pipeline.py` | changed | `complete()`, `visual` option, 3072 max tokens |
| `api/main.py` | changed | parallel sandbox + RAG; new routes |
| `app/ui.py` | changed | three tabs, microphone, read aloud; flowchart button removed |
| `rag/retrieve.py` | changed | builds the glossary index if missing |
| `requirements.txt`, `.env.example`, `.gitignore` | changed | Day 5 settings |
