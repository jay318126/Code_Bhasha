"""[DAY3-FLOW] NEW FILE - code -> flowchart image.

Why not a text-to-image model (Stable Diffusion etc.)? They cannot spell, cannot keep arrows
logically correct, need a GPU and break the offline requirement. Instead the LLM (Gen-AI) returns a
small JSON graph, and we convert it deterministically into Graphviz DOT. Streamlit draws DOT in the
browser (no extra install, works offline). A bad LLM answer can never produce an invalid picture,
because we validate and rebuild the DOT ourselves.
"""
import json
import re
import textwrap

from api import pipeline as P
from api.prompts.templates import build_flowchart_messages

MAX_NODES = 25
LABEL_MAX_CHARS = 80
STYLE = {   # node type -> (graphviz shape, fill colour)
    "start":    ("ellipse",       "#bbf7d0"),
    "end":      ("ellipse",       "#fecaca"),
    "process":  ("box",           "#e0f2fe"),
    "decision": ("diamond",       "#fef08a"),
    "io":       ("parallelogram", "#ddd6fe"),
}


def _esc(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"')


def _label(text: str, width: int = 22) -> str:
    lines = textwrap.wrap(" ".join(str(text).split())[:LABEL_MAX_CHARS], width) or [" "]
    return "\\n".join(_esc(line) for line in lines)


def extract_json(text: str):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    raw = re.sub(r",(\s*[}\]])", r"\1", text[start:end + 1])      # tolerate trailing commas
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None


def json_to_dot(spec: dict):
    """Validate the LLM's graph and build DOT. Returns (dot, stats) or (None, reason)."""
    if not isinstance(spec, dict) or not isinstance(spec.get("nodes"), list) or not spec["nodes"]:
        return None, "no nodes"
    nodes, order = {}, []
    for n in spec["nodes"][:MAX_NODES]:
        if not isinstance(n, dict) or "id" not in n:
            continue
        nid = re.sub(r"\W", "_", str(n["id"]))
        if nid in nodes:
            continue
        ntype = n.get("type") if n.get("type") in STYLE else "process"
        nodes[nid] = {"type": ntype, "label": str(n.get("label", nid))}
        order.append(nid)
    if not nodes:
        return None, "no valid nodes"
    if not any(v["type"] == "start" for v in nodes.values()):
        nodes[order[0]]["type"] = "start"

    edges, seen = [], set()
    for e in spec.get("edges", []) if isinstance(spec.get("edges"), list) else []:
        if not isinstance(e, dict):
            continue
        a, b = re.sub(r"\W", "_", str(e.get("from", ""))), re.sub(r"\W", "_", str(e.get("to", "")))
        if a in nodes and b in nodes and (a, b) not in seen:
            seen.add((a, b))
            edges.append((a, b, str(e.get("label", ""))[:20]))

    out = ['digraph G {', '  graph [rankdir=TB, nodesep=0.4, ranksep=0.5];',
           '  node [fontsize=12, style="filled,rounded"];', '  edge [fontsize=11];']
    for nid in order:
        shape, fill = STYLE[nodes[nid]["type"]]
        style = "filled" if shape != "box" else "filled,rounded"
        out.append(f'  {nid} [label="{_label(nodes[nid]["label"])}", shape={shape}, style="{style}", fillcolor="{fill}"];')
    for a, b, lab in edges:
        out.append(f'  {a} -> {b}' + (f' [label="{_label(lab, 12)}"];' if lab.strip() else ';'))
    out.append("}")
    return "\n".join(out), {"nodes": len(nodes), "edges": len(edges)}


def generate_flowchart(code: str, code_language: str, spoken_language: str, notes: str = "") -> dict:
    """LLM -> JSON graph -> DOT. Retries once with a correction message."""
    messages = build_flowchart_messages(code, code_language, spoken_language, notes)
    reason = "unknown"
    for _ in range(2):
        text = "".join(P.stream_chat(messages, temperature=0.2))
        if re.search(r"\[ERROR\]", text):
            return {"ok": False, "error": text.strip()}
        spec = extract_json(text)
        if spec is not None:
            dot, info = json_to_dot(spec)
            if dot:
                return {"ok": True, "dot": dot, **info}
            reason = info
        else:
            reason = "answer was not valid JSON"
        messages = messages + [{"role": "assistant", "content": text[:1500]},
                               {"role": "user", "content": "That was not usable. Return ONLY the JSON object, "
                                                           "starting with { and ending with }."}]
    return {"ok": False, "error": f"Could not build a flowchart ({reason}). Try again."}


def split_visual(text: str):                                  # [DAY5-FLOW] ADDED: (explanation, dot or None)
    """Cut the optional <diagram> block out of a reply and validate it with json_to_dot()."""
    clean, _, block = text.partition("<diagram>")
    spec = extract_json(block) if block else None
    dot = json_to_dot(spec)[0] if spec else None
    return clean.strip(), dot
