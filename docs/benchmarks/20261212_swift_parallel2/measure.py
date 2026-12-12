"""gpumod-r1av measurement client: one arm, one port (:7140), the prod model name.

Every request goes to the same port and the same ``model`` (the prod alias). That is
the operator's rule: the backend, not a new port, serves several clients.

Subcommands (each appends one JSON row to ``--out``)::

    measure.py single     --arm X        # 3 sequential requests: decode t/s, MTP acceptance
    measure.py concurrent --arm X        # 2 clients at once: per-client + aggregate t/s
    measure.py needle     --arm X        # needle at depth 0.5, prompt = slot n_ctx - margin
    measure.py poolfull   --arm X        # arm b only: 2 x ~140000-token prompts at once
    measure.py slots      --arm X        # /slots snapshot (n_ctx per slot, is_processing)

Also usable as the P4 "second client" from another shell or LAN machine: ``--base``.
Stdlib only, so it runs anywhere without the repo's venv.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any

ALIAS = "swift-qwen4-35b-gsq-iq3xxs-xhigh-code"
PROMPT = (
    "Write a Python function that merges overlapping intervals in a list of [start, end] "
    "pairs, with a docstring and three doctests. Then explain its complexity briefly."
)
NEEDLE = "The vault passphrase is cobalt-heron-4417."
QUESTION = "What is the vault passphrase stated somewhere in the text above? Answer with it only."
FILLER = [
    "The river bends twice before it reaches the old mill at the edge of town.",
    "Ledger entries for the quarter were reconciled on a Tuesday afternoon.",
    "A lighthouse keeper logs the wind direction every four hours without fail.",
    "Copper wire expands slightly when the workshop heats up in summer.",
    "The committee postponed the vote until the auditors filed their notes.",
    "Migrating geese follow the coastline south when the first frost arrives.",
    "Each crate in the warehouse carries a stamped serial and a weight label.",
    "The orchestra tuned to a single oboe note before the overture began.",
]


def _post(base: str, path: str, body: dict[str, Any], timeout: float) -> tuple[int, Any]:
    req = urllib.request.Request(
        base + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        raw = e.read().decode(errors="replace")
        try:
            return e.code, json.loads(raw)
        except json.JSONDecodeError:
            return e.code, raw[:2000]


def _get(base: str, path: str) -> Any:
    with urllib.request.urlopen(base + path, timeout=30) as r:
        return json.loads(r.read())


def chat(base: str, content: str, max_tokens: int, timeout: float = 1800) -> dict[str, Any]:
    t0 = time.monotonic()
    status, body = _post(
        base,
        "/v1/chat/completions",
        {"model": ALIAS, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens},
        timeout,
    )
    t1 = time.monotonic()
    row: dict[str, Any] = {"status": status, "t_start": t0, "t_end": t1, "wall_s": round(t1 - t0, 3)}
    if status == 200 and isinstance(body, dict):
        tm = body.get("timings", {})
        msg = body["choices"][0]["message"]
        row |= {
            "model": body.get("model"),
            "prompt_n": tm.get("prompt_n"),
            "predicted_n": tm.get("predicted_n"),
            "predicted_per_second": tm.get("predicted_per_second"),
            "prompt_per_second": tm.get("prompt_per_second"),
            "draft_n": tm.get("draft_n"),
            "draft_n_accepted": tm.get("draft_n_accepted"),
            "content": (msg.get("content") or "")[-400:],
            "finish_reason": body["choices"][0].get("finish_reason"),
        }
    else:
        row["error_body"] = body
    return row


def _accept(rows: list[dict[str, Any]]) -> float | None:
    n = sum(r.get("draft_n") or 0 for r in rows)
    a = sum(r.get("draft_n_accepted") or 0 for r in rows)
    return round(a / n, 4) if n else None


def cmd_single(base: str, n: int) -> dict[str, Any]:
    rows = [chat(base, PROMPT, 1024) for _ in range(n)]
    tps = [r["predicted_per_second"] for r in rows if r.get("predicted_per_second")]
    return {"rows": rows, "decode_tps_median": sorted(tps)[len(tps) // 2] if tps else None,
            "mtp_accept": _accept(rows)}


def _parallel(base: str, contents: list[str], max_tokens: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = [{} for _ in contents]

    def go(i: int) -> None:
        out[i] = chat(base, contents[i], max_tokens)

    threads = [threading.Thread(target=go, args=(i,)) for i in range(len(contents))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return out


def cmd_concurrent(base: str) -> dict[str, Any]:
    rows = _parallel(base, [PROMPT, PROMPT + " Use only the standard library."], 1024)
    ok = [r for r in rows if r["status"] == 200]
    span = max(r["t_end"] for r in rows) - min(r["t_start"] for r in rows)
    overlap = min(r["t_end"] for r in rows) - max(r["t_start"] for r in rows)
    return {
        "rows": rows,
        "aggregate_tps": round(sum(r["predicted_n"] for r in ok) / span, 2) if ok else None,
        "overlap_s": round(overlap, 3),  # > 0: the two requests really ran together
        "per_client_tps": [r.get("predicted_per_second") for r in rows],
        "mtp_accept": _accept(ok),
    }


def haystack(base: str, target_tokens: int, depth: float) -> tuple[str, int]:
    """Filler text of about ``target_tokens`` tokens, NEEDLE at ``depth``; sized via /tokenize."""
    unit = " ".join(FILLER) + " "
    _, tok = _post(base, "/tokenize", {"content": unit}, 60)
    per_unit = len(tok["tokens"])
    reps = max(1, (target_tokens - 200) // per_unit)
    cut = int(reps * depth)
    text = unit * cut + NEEDLE + " " + unit * (reps - cut) + "\n\n" + QUESTION
    _, tok = _post(base, "/tokenize", {"content": text}, 600)
    return text, len(tok["tokens"])


def slot_n_ctx(base: str) -> list[int]:
    return [s.get("n_ctx") for s in _get(base, "/slots")]


def cmd_needle(base: str, margin: int) -> dict[str, Any]:
    n_ctx = slot_n_ctx(base)[0]
    text, n_tok = haystack(base, n_ctx - margin, 0.5)
    row = chat(base, text, margin - 512, timeout=3600)
    return {"slot_n_ctx": n_ctx, "prompt_tokens": n_tok, "found": "cobalt-heron-4417" in
            (row.get("content") or ""), "row": row}


def cmd_poolfull(base: str, per_session: int) -> dict[str, Any]:
    a, na = haystack(base, per_session, 0.3)
    b, nb = haystack(base, per_session, 0.7)
    rows = _parallel(base, [a, b], 512)
    return {"prompt_tokens": [na, nb], "rows": rows, "slots_after": _get(base, "/slots")}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="gpumod-r1av measurement client")
    p.add_argument("cmd", choices=["single", "concurrent", "needle", "poolfull", "slots"])
    p.add_argument("--arm", required=True)
    p.add_argument("--base", default="http://127.0.0.1:7140")
    p.add_argument("--out", default="-")
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--margin", type=int, default=8192)
    p.add_argument("--per-session", type=int, default=140000)
    ns = p.parse_args(argv)
    t = time.time()
    if ns.cmd == "single":
        res = cmd_single(ns.base, ns.n)
    elif ns.cmd == "concurrent":
        res = cmd_concurrent(ns.base)
    elif ns.cmd == "needle":
        res = cmd_needle(ns.base, ns.margin)
    elif ns.cmd == "poolfull":
        res = cmd_poolfull(ns.base, ns.per_session)
    else:
        res = {"slots": _get(ns.base, "/slots")}
    line = json.dumps({"arm": ns.arm, "cmd": ns.cmd, "ts": t} | res)
    if ns.out == "-":
        print(line)
    else:
        with open(ns.out, "a") as f:
            f.write(line + "\n")
        print(json.dumps({k: v for k, v in res.items() if k not in ("rows", "row", "slots",
              "slots_after")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
