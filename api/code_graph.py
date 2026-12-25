"""[DAY5-TRACE] NEW FILE - flowchart built from Python's syntax tree (no LLM), current line highlighted."""
import ast
import json


def code_flowchart(code: str, current: int | None = None) -> str:    # [DAY5-TRACE]
    lines, dot = code.splitlines(), ["digraph G {", "node [shape=box, style=filled, fillcolor=white];"]

    def edge(a, b, label=""):
        dot.append(f'{a} -> {b} [label="{label}"];')

    def block(body, preds, loop=None):                               # returns the open exits of this block
        for s in body:
            n = f"L{s.lineno}_{s.col_offset}"
            shape = "diamond" if isinstance(s, (ast.If, ast.While, ast.For, ast.Match)) else "box"
            fill = "gold" if s.lineno == current else "white"
            label = json.dumps(lines[s.lineno - 1].strip(), ensure_ascii=False)
            dot.append(f"{n} [label={label}, shape={shape}, fillcolor={fill}];")
            for p, text in preds:
                edge(p, n, text)
            preds = [(n, "")]
            if isinstance(s, ast.If):
                preds = block(s.body, [(n, "yes")], loop) + (
                    block(s.orelse, [(n, "no")], loop) if s.orelse else [(n, "no")])
            elif isinstance(s, (ast.For, ast.While)):
                breaks = []
                for p, text in block(s.body, [(n, "yes")], (n, breaks)):
                    edge(p, n, text)
                preds = block(s.orelse, [(n, "done")], loop) + breaks
            elif isinstance(s, (ast.FunctionDef, ast.ClassDef)):
                block(s.body, [(n, "inside")])
                preds = [(n, "")]
            elif isinstance(s, ast.Match):
                preds = [(n, "no match")]
                for case in s.cases:
                    preds += block(case.body, [(n, "case")], loop)
            elif isinstance(s, ast.With):
                preds = block(s.body, preds, loop)
            elif isinstance(s, ast.Try):
                ok = block(s.orelse, block(s.body, preds, loop), loop)
                for h in s.handlers:
                    ok += block(h.body, [(n, "error")], loop)
                preds = block(s.finalbody, ok, loop)
            elif isinstance(s, ast.Break) and loop:
                loop[1].append((n, "break"))
                preds = []
            elif isinstance(s, ast.Continue) and loop:
                edge(n, loop[0], "continue")
                preds = []
            elif isinstance(s, (ast.Return, ast.Raise)):
                preds = []
        return preds

    block(ast.parse(code).body, [])
    return "\n".join(dot + ["}"])
