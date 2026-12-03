"""Throwaway needle-in-a-haystack fit check for gpumod-hs69.8 (stdlib only).

Builds filler text with a random 8-char needle at ``--depth`` (fraction of the filler
before the needle, default 0.5), sized via the server's /tokenize to ``ctx - 2048``
prompt tokens, POSTs /completion (``--n-predict``, default 1024, temp 0) and checks that
the needle comes back. Prints one JSON line, including the decode speed of the answer
at that depth (``timings.predicted_per_second``) and ``stop_type`` (``limit`` means the
answer hit ``--n-predict``).

Usage: python -I needle.py <port> <ctx> [--margin 2048] [--depth 0.5] [--n-predict 1024]
"""

from __future__ import annotations

import argparse
import json
import random
import string
import sys
import time
import urllib.request

FILLER = (
    "The quarterly maintenance log notes that the north pump was inspected, "
    "the filters were replaced, and the pressure readings stayed within range. "
)


def _post(url: str, body: dict[str, object], timeout: float) -> dict[str, object]:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (localhost)
        out: dict[str, object] = json.loads(resp.read())
        return out


def _ntok(base: str, text: str) -> int:
    toks = _post(f"{base}/tokenize", {"content": text}, 120)["tokens"]
    assert isinstance(toks, list)
    return len(toks)


def build(base: str, target: int, needle: str, depth: float = 0.5) -> str:
    fact = f"\nIMPORTANT: the secret code is {needle}. Remember it.\n"
    question = "\n\nQuestion: What is the secret code? Answer: The secret code is"
    per = _ntok(base, FILLER * 20) / 20
    n = max(1, int((target - _ntok(base, fact + question)) / per))
    for _ in range(4):  # converge on the target from the measured count
        before = int(n * depth)
        text = FILLER * before + fact + FILLER * (n - before) + question
        got = _ntok(base, text)
        if abs(got - target) <= 64:
            return text
        n = max(1, n + int((target - got) / per))
    return text


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("port", type=int)
    ap.add_argument("ctx", type=int)
    ap.add_argument("--margin", type=int, default=2048)
    ap.add_argument("--depth", type=float, default=0.5)
    ap.add_argument("--n-predict", type=int, default=1024)
    ap.add_argument("--timeout", type=float, default=3600)
    a = ap.parse_args()
    if not 0.0 <= a.depth <= 1.0:
        ap.error("--depth must be within [0, 1]")
    base = f"http://127.0.0.1:{a.port}"
    needle = "".join(random.choices(string.ascii_uppercase + string.digits, k=8))  # noqa: S311
    prompt = build(base, a.ctx - a.margin, needle, a.depth)
    t0 = time.monotonic()
    resp = _post(
        f"{base}/completion",
        {"prompt": prompt, "n_predict": a.n_predict, "temperature": 0, "cache_prompt": False},
        a.timeout,
    )
    content = str(resp.get("content", ""))
    timings = resp.get("timings", {})
    assert isinstance(timings, dict)
    row = {
        "ctx": a.ctx,
        "depth": a.depth,
        "prompt_n": timings.get("prompt_n"),
        "prompt_per_second": timings.get("prompt_per_second"),
        "predicted_n": timings.get("predicted_n"),
        "predicted_per_second": timings.get("predicted_per_second"),
        "stop_type": resp.get("stop_type"),
        "wall_s": round(time.monotonic() - t0, 1),
        "needle": needle,
        "found": needle in content,
        "answer_head": content.strip()[:80],
    }
    print(json.dumps(row))
    return 0 if row["found"] else 1


if __name__ == "__main__":
    sys.exit(main())
