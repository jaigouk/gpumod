"""Throwaway reasoning-effort probe for gpumod-bqt2.1 (C1 rung a) and C2 (engine strata).

gpumod-n34r copy: adds ``--arm-id``, written as ``arm_id`` into each row.

Sends the five coding-benchmark prompts (L1-L5 from ``LEVEL_REGISTRY``, one each) to
``/v1/chat/completions`` with the QWEN4_THINKING sampler and ``max_tokens`` 32768, the same
body shape the coding runner posts (no ``model`` field unless ``--model`` is given).
The effort itself is set server-side (llama.cpp ``--chat-template-kwargs``); ``--effort``
only labels the row, and ``--kwargs`` (optional) records the kwargs JSON the server was
started with, so a row says which template kwargs produced it.

Reasoning tokens per response resolve like the coding runner does:
``usage.completion_tokens_details.reasoning_tokens`` when the server reports it, else
``POST /tokenize`` of ``reasoning_content`` (llama-server), else 0 for an empty
reasoning_content. Appends one row to ``--out``:
``{"engine","effort","n","reasoning_tokens_mean","http_ok", ...per-prompt detail}``.

Usage: uv run python effort.py --port 7199 --engine llamacpp --effort low --out effort.jsonl
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.error
import urllib.request
from typing import Any

from gpumod.benchmarks.coding.levels import LEVEL_REGISTRY, get_level
from gpumod.benchmarks.coding.sampler_config import QWEN4_THINKING


def _post(url: str, body: dict[str, Any], timeout: float) -> tuple[int, dict[str, Any]]:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (localhost)
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read())
        except ValueError:
            return e.code, {}


def _reasoning_tokens(base: str, usage: dict[str, Any], reasoning: str) -> tuple[int | None, str]:
    details = usage.get("completion_tokens_details") or {}
    if isinstance(details, dict) and details.get("reasoning_tokens") is not None:
        return int(details["reasoning_tokens"]), "usage"
    if not reasoning:
        return 0, "empty"
    code, out = _post(f"{base}/tokenize", {"content": reasoning}, 120)
    if code == 200 and isinstance(out.get("tokens"), list):
        return len(out["tokens"]), "tokenize"
    return None, "unavailable"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--engine", choices=("llamacpp", "strata"), required=True)
    ap.add_argument("--effort", choices=("off", "low", "high", "xhigh"), required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--arm-id", default=None, help="registry/preset id this row belongs to")
    ap.add_argument("--kwargs", default=None, help="server --chat-template-kwargs, recorded only")
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    base = f"http://127.0.0.1:{a.port}"
    per: list[dict[str, Any]] = []
    for lvl in sorted(LEVEL_REGISTRY):
        body: dict[str, Any] = {
            "messages": [{"role": "user", "content": get_level(lvl).prompt}],
            "max_tokens": a.max_tokens,
            **QWEN4_THINKING.to_dict(),
        }
        if a.model:
            body["model"] = a.model
        t0 = time.monotonic()
        code, out = _post(f"{base}/v1/chat/completions", body, a.timeout)
        wall = round(time.monotonic() - t0, 1)
        choice = (out.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        reasoning = msg.get("reasoning_content") or ""
        usage = out.get("usage") or {}
        rt, src = _reasoning_tokens(base, usage, reasoning) if code == 200 else (None, "http")
        per.append(
            {
                "level": lvl,
                "http": code,
                "reasoning_tokens": rt,
                "reasoning_src": src,
                "completion_tokens": usage.get("completion_tokens"),
                "content_chars": len(msg.get("content") or ""),
                "finish": choice.get("finish_reason"),
                "wall_s": wall,
                "error": None if code == 200 else str(out.get("error", ""))[:200],
            }
        )
        print(json.dumps(per[-1]), flush=True)
    toks = [p["reasoning_tokens"] for p in per if p["reasoning_tokens"] is not None]
    row = {
        "arm_id": a.arm_id,
        "engine": a.engine,
        "effort": a.effort,
        "n": len(per),
        "reasoning_tokens_mean": round(statistics.fmean(toks), 1) if toks else None,
        "http_ok": all(p["http"] == 200 for p in per),
        **({"kwargs": a.kwargs} if a.kwargs else {}),
        "completion_tokens_mean": round(
            statistics.fmean([p["completion_tokens"] or 0 for p in per]), 1
        ),
        "wall_s_mean": round(statistics.fmean([p["wall_s"] for p in per]), 1),
        "sampler": "qwen4_thinking",
        "max_tokens": a.max_tokens,
        "per_level": per,
    }
    with open(a.out, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps({k: v for k, v in row.items() if k != "per_level"}))
    return 0 if row["http_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
