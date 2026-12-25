"""Phase 0: record speed + RAM of each local model. Run:  python eval/benchmark_hw.py
Saves eval/hardware.json - paste these numbers in your pitch ("minimum hardware")."""
import json
import os
import platform
import time

import psutil
import requests

OLLAMA = os.getenv("OLLAMA_URL", "http://localhost:11434")
MODELS = ["qwen3:4b", "qwen2.5-coder:3b"]
PROMPT = "Explain in Tamil what this Python code does:\nfor i in range(3):\n    print(i)\n/no_think"


def bench(model: str) -> dict:
    ram_before = psutil.virtual_memory().used
    t0, first = time.perf_counter(), None
    final = {}
    with requests.post(f"{OLLAMA}/api/chat", stream=True, timeout=(5, 600), json={
        "model": model, "stream": True, "think": False,
        "messages": [{"role": "user", "content": PROMPT}],
        "options": {"num_ctx": 4096, "temperature": 0.3},
    }) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line:
                continue
            d = json.loads(line)
            if first is None and d.get("message", {}).get("content"):
                first = time.perf_counter() - t0
            if d.get("done"):
                final = d
    tps = final.get("eval_count", 0) / max(final.get("eval_duration", 1) / 1e9, 1e-9)
    return {
        "model": model,
        "first_token_s": round(first or -1, 2),
        "tokens_per_sec": round(tps, 1),
        "total_s": round(time.perf_counter() - t0, 1),
        "approx_ram_used_gb": round((psutil.virtual_memory().used - ram_before) / 1e9, 2),
    }


if __name__ == "__main__":
    info = {
        "cpu": platform.processor(), "cores": psutil.cpu_count(logical=False),
        "total_ram_gb": round(psutil.virtual_memory().total / 1e9, 1), "results": [],
    }
    for m in MODELS:
        print(f"Benchmarking {m} (first run includes model load)...")
        try:
            info["results"].append(bench(m))
            print(info["results"][-1])
        except requests.RequestException as e:
            print(f"  skipped {m}: {e}")
    with open(os.path.join(os.path.dirname(__file__), "hardware.json"), "w") as f:
        json.dump(info, f, indent=2)
    print("Saved eval/hardware.json")
