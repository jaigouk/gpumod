"""Throwaway speed smoke over /v1/chat/completions for gpumod-bqt2.2 (stdlib only).

Mirrors smoke.sh for an OpenAI-style server: REPS x a 512-token decode (same LRU-cache
prompt, temperature 0, reasoning_effort "off" so every rep decodes answer tokens) and one
~8K-token prefill (the same synthetic code lines, max_tokens 1). Uses the response's
llama.cpp-style ``timings`` when present, else wall-clock rates (marked ``src: wall``).
Writes one JSON object per request to --out and prints a summary line:
``{decode_tps, prefill_tps, accept, src}``.

Usage: python -I strata_smoke.py <port> --out rung.jsonl [--model ID] [--reps 5]
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I drops the script dir
from needle_chat import chat  # noqa: E402

DECODE = (
    "Write a complete, well-commented Python module implementing an LRU cache with TTL expiry, "
    "thread safety, and unit tests using pytest. Explain the design first."
)
PREFILL = "".join(
    f"def helper_{i}(x):\n    return (x * {i} + {i % 7}) % {i + 13}\n" for i in range(290)
) + "\n# Summarise what the functions above do in one sentence:\n"


def one(port: int, a: argparse.Namespace, kind: str, text: str, n: int) -> dict[str, object]:
    body: dict[str, object] = {
        "messages": [{"role": "user", "content": text}],
        "max_tokens": n,
        "temperature": 0,
        "reasoning_effort": "off",
    }
    if a.model:
        body["model"] = a.model
    code, out, wall = chat(f"http://127.0.0.1:{port}", body, 1800)
    usage = out.get("usage") or {}
    t = out.get("timings") or {}
    pt, ct = usage.get("prompt_tokens"), usage.get("completion_tokens")
    row: dict[str, object] = {"kind": kind, "http": code, "prompt_n": pt, "predicted_n": ct, "wall_s": round(wall, 2)}
    if t.get("predicted_per_second") or t.get("prompt_per_second"):
        row.update(
            src="timings",
            prompt_per_second=t.get("prompt_per_second"),
            predicted_per_second=t.get("predicted_per_second"),
            draft_n=t.get("draft_n"),
            draft_n_accepted=t.get("draft_n_accepted"),
        )
    else:
        row.update(
            src="wall",
            prompt_per_second=(pt / wall) if (kind == "prefill" and pt) else None,
            predicted_per_second=(ct / wall) if (kind == "decode" and ct) else None,
        )
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("port", type=int)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    rows = [one(a.port, a, "decode", DECODE, 512) for _ in range(a.reps)]
    rows.append(one(a.port, a, "prefill", PREFILL, 1))
    with open(a.out, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    dec = [r["predicted_per_second"] for r in rows if r["kind"] == "decode" and r["predicted_per_second"]]
    dn = sum(int(r.get("draft_n") or 0) for r in rows)  # type: ignore[call-overload]
    da = sum(int(r.get("draft_n_accepted") or 0) for r in rows)  # type: ignore[call-overload]
    summ = {
        "decode_tps": statistics.fmean(dec) if dec else None,  # type: ignore[arg-type]
        "prefill_tps": rows[-1]["prompt_per_second"],
        "accept": (da / dn) if dn else None,
        "src": rows[0]["src"],
        "http_ok": all(r["http"] == 200 for r in rows),
    }
    print(json.dumps(summ))
    return 0 if summ["http_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
