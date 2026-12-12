"""Throwaway records-recall probe for gpumod-n34r (descriptive probe B, stdlib only).

Exact long-context recall, which the needle check does not stress: an external 16 GB-card
guide found llama.cpp 3-bit Qwen4 exact recall correct at 123K/248K but wrong at 435K.

For each target size T in (120000, 240000, ctx - 40000):
  - the prompt is N numbered records ``Record <i>: code <6 uppercase alnum>`` with codes
    drawn from ``random.Random(T)``, then one question
    ``What is the code of record <k>? Reply with the code only.`` with
    ``k = random.Random(T + 1).randrange(N)``;
  - N is scaled with the server's /tokenize until the prompt is within 2% of T tokens;
  - POST /v1/chat/completions, temperature 0, max_tokens 64, cache_prompt false, thinking
    off (``{"reasoning_effort":"off","enable_thinking":false}``; off never stands alone,
    20261205 rung a), client timeout 1800 s. A timeout is recorded as
    ``answer: "timeout", correct: false``, never dropped.

Appends one row per target to ``--out``:
``{arm_id, label:"recall_<T>", target_tokens, prompt_n, records, index, expected, answer,
correct, prompt_ms, prompt_per_second, xid_delta}``. ``correct`` = the expected code
appears as a whole token in the answer. ``xid_delta`` = kernel ``Xid`` lines this boot after
the request minus before it.

Usage: python3 -I recall.py --arm-id <id> --port 7199 --ctx 524288 --out recall.jsonl
       python3 -I recall.py --selftest   # offline check of the prompt builder (no server)
"""

from __future__ import annotations

import argparse
import json
import random
import re
import socket
import string
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable

ALPHABET = string.ascii_uppercase + string.digits
TOLERANCE = 0.02


def _post(url: str, body: dict[str, object], timeout: float) -> dict[str, object]:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (localhost)
        out: dict[str, object] = json.loads(resp.read())
        return out


def xids() -> int:
    try:
        out = subprocess.run(
            ["journalctl", "-k", "-b", "--no-pager", "-q"],  # noqa: S607
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return 0
    return sum(1 for line in out.splitlines() if "Xid" in line)


def codes(seed: int, n: int) -> list[str]:
    rng = random.Random(seed)  # noqa: S311 (reproducible test data, not crypto)
    return ["".join(rng.choice(ALPHABET) for _ in range(6)) for _ in range(n)]


def render(seed: int, n: int) -> tuple[str, int, str]:
    cs = codes(seed, n)
    k = random.Random(seed + 1).randrange(n)  # noqa: S311
    body = "".join(f"Record {i}: code {c}\n" for i, c in enumerate(cs))
    question = f"\nWhat is the code of record {k}? Reply with the code only."
    return body + question, k, cs[k]


def build(target: int, ntok: Callable[[str], int]) -> tuple[str, int, int, str, int]:
    """Return (prompt, records, index, expected, tokens) within TOLERANCE of target."""
    per = ntok(render(target, 200)[0]) / 200
    n = max(1, int(target / per))
    best: tuple[str, int, int, str, int] | None = None
    for _ in range(8):
        prompt, k, exp = render(target, n)
        got = ntok(prompt)
        cand = (prompt, n, k, exp, got)
        if best is None or abs(got - target) < abs(best[4] - target):
            best = cand
        if abs(got - target) <= TOLERANCE * target:
            return cand
        n = max(1, n + int((target - got) / per))
    assert best is not None
    return best


def answered(expected: str, answer: str) -> bool:
    return expected in re.findall(r"[A-Z0-9]+", answer.upper())


def selftest() -> int:
    def ntok(s: str) -> int:
        return len(s) // 3  # rough stand-in for a tokenizer

    for t in (120000, 240000, 484288):
        prompt, n, k, exp, got = build(t, ntok)
        assert abs(got - t) <= TOLERANCE * t, (t, got)
        assert f"Record {k}: code {exp}\n" in prompt
        assert prompt.endswith(f"record {k}? Reply with the code only.")
        assert render(t, n) == (prompt, k, exp)  # deterministic
        print(json.dumps({"target": t, "records": n, "index": k, "expected": exp, "tok": got}))
    assert answered("AB12CD", "The code is AB12CD.")
    assert not answered("AB12CD", "XAB12CD")
    print("selftest ok")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-id")
    ap.add_argument("--port", type=int, default=7199)
    ap.add_argument("--ctx", type=int)
    ap.add_argument("--out")
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not (a.arm_id and a.ctx and a.out):
        ap.error("--arm-id, --ctx and --out are required")
    base = f"http://127.0.0.1:{a.port}"

    def ntok(text: str) -> int:
        toks = _post(f"{base}/tokenize", {"content": text}, 300)["tokens"]
        assert isinstance(toks, list)
        return len(toks)

    rc = 0
    for target in (120000, 240000, a.ctx - 40000):
        prompt, n, k, exp, _ = build(target, ntok)
        body = {
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": 64,
            "cache_prompt": False,
            "chat_template_kwargs": {"reasoning_effort": "off", "enable_thinking": False},
        }
        x0 = xids()
        answer, prompt_n, prompt_ms, pps = "timeout", None, None, None
        try:
            resp = _post(f"{base}/v1/chat/completions", body, a.timeout)
            choice = (resp.get("choices") or [{}])[0]  # type: ignore[index]
            answer = str((choice.get("message") or {}).get("content") or "")  # type: ignore[union-attr]
            tm = resp.get("timings") or {}
            usage = resp.get("usage") or {}
            prompt_n = tm.get("prompt_n", usage.get("prompt_tokens"))  # type: ignore[union-attr]
            prompt_ms = tm.get("prompt_ms")  # type: ignore[union-attr]
            pps = tm.get("prompt_per_second")  # type: ignore[union-attr]
        except (TimeoutError, socket.timeout):
            pass
        except urllib.error.URLError as e:
            if not isinstance(e.reason, (TimeoutError, socket.timeout)):
                answer = f"error: {e}"[:200]
                rc = 1
        row = {
            "arm_id": a.arm_id,
            "label": f"recall_{target}",
            "target_tokens": target,
            "prompt_n": prompt_n,
            "records": n,
            "index": k,
            "expected": exp,
            "answer": answer[:200],
            "correct": answered(exp, answer) if answer != "timeout" else False,
            "prompt_ms": prompt_ms,
            "prompt_per_second": pps,
            "xid_delta": xids() - x0,
        }
        with open(a.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
