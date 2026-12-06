"""Throwaway needle-in-a-haystack over /v1/chat/completions for gpumod-bqt2.2 (stdlib only).

Strata has no /tokenize, so the prompt is sized by calibration: one short request reports
``usage.prompt_tokens`` for a known number of filler repeats, which gives tokens per repeat;
the full prompt targets ``ctx - margin`` tokens. The needle sits at ``--depth`` of the filler.
The request asks for the code with temperature 0 and, by default, ``reasoning_effort: "off"``
(the needle checks retrieval, not reasoning). Found = the needle appears in ``content`` or in
``reasoning_content``. Prints one JSON line with the measured prompt size and the timings
block if the server returns one (else wall-clock rates).

Usage: python -I needle_chat.py <port> <ctx> [--model ID] [--depth 0.5] [--margin 4096]
"""

from __future__ import annotations

import argparse
import json
import random
import string
import sys
import time
import urllib.error
import urllib.request
from typing import Any

FILLER = (
    "The quarterly maintenance log notes that the north pump was inspected, "
    "the filters were replaced, and the pressure readings stayed within range. "
)
QUESTION = "\n\nQuestion: What is the secret code? Reply with the code only."


def chat(base: str, body: dict[str, Any], timeout: float) -> tuple[int, dict[str, Any], float]:
    req = urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (localhost)
            return resp.status, json.loads(resp.read()), time.monotonic() - t0
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            return e.code, json.loads(raw), time.monotonic() - t0
        except ValueError:
            return e.code, {"error": raw[:300].decode(errors="replace")}, time.monotonic() - t0


def body_for(text: str, a: argparse.Namespace, max_tokens: int) -> dict[str, Any]:
    b: dict[str, Any] = {
        "messages": [{"role": "user", "content": text}],
        "max_tokens": max_tokens,
        "temperature": 0,
    }
    if a.model:
        b["model"] = a.model
    if a.effort:
        b["reasoning_effort"] = a.effort
    return b


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("port", type=int)
    ap.add_argument("ctx", type=int)
    ap.add_argument("--model", default=None)
    ap.add_argument("--depth", type=float, default=0.5)
    ap.add_argument("--margin", type=int, default=4096)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--effort", default="off", help='per-request reasoning_effort ("" = none)')
    ap.add_argument("--timeout", type=float, default=3600)
    a = ap.parse_args()
    base = f"http://127.0.0.1:{a.port}"
    needle = "".join(random.choices(string.ascii_uppercase + string.digits, k=8))  # noqa: S311
    fact = f"\nIMPORTANT: the secret code is {needle}. Remember it.\n"

    calib_n = 400
    code, out, _ = chat(base, body_for(FILLER * calib_n + fact + QUESTION, a, 1), 600)
    base_tok = (out.get("usage") or {}).get("prompt_tokens") if code == 200 else None
    code0, out0, _ = chat(base, body_for(fact + QUESTION, a, 1), 600)
    fixed = (out0.get("usage") or {}).get("prompt_tokens") if code0 == 200 else None
    if not base_tok or not fixed:
        print(json.dumps({"ctx": a.ctx, "depth": a.depth, "found": False, "error": f"calibration http {code}/{code0}"}))
        return 1
    per = (base_tok - fixed) / calib_n
    n = max(1, int((a.ctx - a.margin - fixed) / per))
    before = int(n * a.depth)
    text = FILLER * before + fact + FILLER * (n - before) + QUESTION
    code, out, wall = chat(base, body_for(text, a, a.max_tokens), a.timeout)
    choice = (out.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    usage = out.get("usage") or {}
    timings = out.get("timings") or {}
    pt, ct = usage.get("prompt_tokens"), usage.get("completion_tokens")
    row = {
        "ctx": a.ctx,
        "depth": a.depth,
        "http": code,
        "prompt_n": pt,
        "predicted_n": ct,
        "prompt_per_second": timings.get("prompt_per_second"),
        "predicted_per_second": timings.get("predicted_per_second"),
        "wall_s": round(wall, 1),
        "finish": choice.get("finish_reason"),
        "needle": needle,
        "found": needle in content or needle in reasoning,
        "found_in": "content" if needle in content else ("reasoning" if needle in reasoning else None),
        "answer_head": content.strip()[:80],
        "error": None if code == 200 else str(out.get("error"))[:200],
    }
    print(json.dumps(row))
    return 0 if row["found"] else 1


if __name__ == "__main__":
    sys.exit(main())
