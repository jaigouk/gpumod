"""gpumod-m8gu: measure the code member at several ``--cache-ram`` values (one GPU window).

The code member (``swift-qwen4-35b-gsq-iq3xxs-xhigh-code``, loopback :7145, ``--parallel 2
-kvu``) sets no ``--cache-ram``, so it runs at llama.cpp's 8192 MiB default. Each arm runs
the installed unit's own ExecStart with only ``--cache-ram N`` set, as a transient user unit
``m8gu-arm-<N>``. The committed preset is never edited during the window.

Subcommands::

    measure.py arm      --unit F --cache-ram N --print|--launch   # transient unit argv
    measure.py workload --arm N --pid P --out results.jsonl        # 4 conversations / 2 slots
    measure.py cc16     --arm N --out results.jsonl [--json-out F]  # closing 16-client check
    measure.py decide   --results results.jsonl                    # the PREREG decision rule

``cc16`` is ``gpumod llama-swap check-concurrency --clients 16`` aimed at the arm itself: the
same ``gpumod.services.concurrency_check`` plan and judge (limit 32, 2 expected slots, the
arm's loopback ``/slots``). The CLI cannot be used here: llama-swap is stopped for the window,
and a bare llama-server's ``/v1/models`` carries no load status, so the CLI refuses it.

Workload (pre-registered in PREREG.md): 4 conversations A-D, each with its OWN synthetic
code context of about ``--ctx-tokens`` tokens (distinct per conversation, so one slot's KV
can never serve another conversation's prefix). Turns run in pairs on the 2 slots in a fixed
order: round r = (A, B) together, then (C, D) together, for 3 rounds. Turn 1 of each
conversation is a cold prefill; turns 2-3 are *resumed* turns: the conversation's slot was
taken by another conversation in between, so its prefix comes back only from the host-RAM
prompt cache (``--cache-idle-slots``), or is re-prefilled when the cache cannot hold it.
Every turn re-sends the conversation's context plus a new question.

Stdlib only. The pure helpers are pinned by tests/unit/test_bench_code_cache_ram.py.
"""

from __future__ import annotations

import argparse
import json
import random
import shlex
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ALIAS = "swift-qwen4-35b-gsq-iq3xxs-xhigh-code"
CONVERSATIONS = ("A", "B", "C", "D")
TURNS = 3
ARMS = (8192, 4096, 0)  # PREREG order; 8192 is the current (default) value
TTFT_RATIO_MAX = 1.25  # PREREG: resumed-turn TTFT p50 <= 1.25x the 8192 arm
MEM_FLOOR_MIB = 4096  # PREREG: MemAvailable minimum during the arm
QUESTIONS = (
    "Which function in the module above has the largest integer constant? Name it only.",
    "Name one function above that calls no other function. Answer with its name only.",
    "How many parameters does the first function above take? Answer with a number only.",
)

# --------------------------------------------------------------------------- unit / argv


def parse_unit(text: str) -> tuple[dict[str, str], list[str]]:
    """Return (Environment= vars, ExecStart argv) of a rendered llama.cpp unit."""
    env: dict[str, str] = {}
    exec_lines: list[str] | None = None
    collecting = False
    for raw in text.splitlines():
        line = raw.strip()
        if collecting and exec_lines is not None:
            exec_lines.append(line.rstrip("\\").strip())
            collecting = line.endswith("\\")
            continue
        if line.startswith("Environment="):
            for item in shlex.split(line.removeprefix("Environment=")):
                key, _, value = item.partition("=")
                env[key] = value
        elif line.startswith("ExecStart="):
            exec_lines = [line.removeprefix("ExecStart=").rstrip("\\").strip()]
            collecting = line.endswith("\\")
    if exec_lines is None:
        raise ValueError("no ExecStart= line in unit")
    return env, shlex.split(" ".join(exec_lines))


def set_cache_ram(argv: list[str], mib: int) -> list[str]:
    """``argv`` with exactly one ``--cache-ram <mib>`` (replaced if present, else appended).

    The short form ``-cram`` is folded into the long one, so the result never carries both.
    """
    out: list[str] = []
    skip = False
    for tok in argv:
        if skip:
            skip = False
        elif tok in ("--cache-ram", "-cram"):
            skip = True
        else:
            out.append(tok)
    return [*out, "--cache-ram", str(mib)]


def unit_name(mib: int) -> str:
    return f"m8gu-arm-{mib}"


def systemd_run_argv(mib: int, env: dict[str, str], argv: list[str]) -> list[str]:
    cmd = ["systemd-run", "--user", f"--unit={unit_name(mib)}", "--property=TimeoutStopSec=60"]
    cmd += [f"--setenv={k}={v}" for k, v in env.items()]
    return [*cmd, *argv]


def arm_command(unit_text: str, mib: int) -> tuple[dict[str, str], list[str]]:
    """(env, argv) of one arm: the installed unit's argv, loopback asserted, cache-ram set."""
    env, argv = parse_unit(unit_text)
    if "--host" in argv and argv[argv.index("--host") + 1] != "127.0.0.1":
        raise ValueError("installed unit is not loopback; refusing to run an arm on the LAN")
    return env, set_cache_ram(argv, mib)


# --------------------------------------------------------------------------- workload


def schedule(
    convs: tuple[str, ...] = CONVERSATIONS, turns: int = TURNS
) -> list[list[tuple[str, int]]]:
    """Fixed order of concurrent pairs: per round (A,B) then (C,D); turns counted from 1."""
    pairs = [convs[i : i + 2] for i in range(0, len(convs), 2)]
    return [[(c, t) for c in pair] for t in range(1, turns + 1) for pair in pairs]


def code_context(conv: str, n_funcs: int) -> str:
    """Deterministic synthetic Python module, distinct per conversation (seeded by ``conv``)."""
    rng = random.Random(f"m8gu-{conv}")
    verbs = ("merge", "split", "score", "rank", "parse", "fold", "scan", "pack", "probe", "trim")
    nouns = ("ledger", "segment", "bucket", "token", "window", "record", "shard", "frame")
    lines = [
        f'"""Module {conv}: synthetic utilities for the gpumod-m8gu cache-ram workload."""',
        "",
    ]
    for i in range(n_funcs):
        name = f"{rng.choice(verbs)}_{rng.choice(nouns)}_{conv.lower()}{i}"
        a, b, k = rng.randint(2, 97), rng.randint(2, 97), rng.randint(100, 99999)
        callee = f"_helper_{conv.lower()}{rng.randint(0, max(i, 1))}" if i % 3 else None
        lines += [
            f"def {name}(items, limit={a}, scale={b}):",
            f'    """Return the {rng.choice(nouns)}s of ``items`` folded with constant {k}."""',
            "    out = []",
            "    for idx, item in enumerate(items):",
            f"        if idx >= limit or item % {a} == {b % a}:",
            "            continue",
            f"        out.append((item * scale + {k}) % {a + b})",
            f"    return {callee}(out) if out else []" if callee else "    return out",
            "",
        ]
    return "\n".join(lines)


def turn_prompt(context: str, turn: int) -> str:
    return f"{context}\n\n# Question {turn}\n{QUESTIONS[(turn - 1) % len(QUESTIONS)]}"


def percentile(values: list[float], q: float) -> float | None:
    """Nearest-rank percentile (q in 0..100); None for no values."""
    if not values:
        return None
    s = sorted(values)
    rank = max(1, -(-len(s) * q // 100))  # ceil(len*q/100), at least 1
    return s[int(rank) - 1]


def parse_kb(text: str, key: str) -> int | None:
    """Value in kB of ``key:`` in a /proc status or meminfo text."""
    for line in text.splitlines():
        if line.startswith(f"{key}:"):
            return int(line.split()[1])
    return None


# --------------------------------------------------------------------------- summary / decision


def summarize_arm(turns: list[dict[str, Any]], host: dict[str, Any]) -> dict[str, Any]:
    """Per-arm summary from the turn rows and the host sampler result."""
    ok = [r for r in turns if r.get("status") == 200 and r.get("ttft_s") is not None]
    resumed = [r for r in ok if r["turn"] >= 2]
    cold = [r for r in ok if r["turn"] == 1]
    ttft = [float(r["ttft_s"]) for r in resumed]
    pn = [float(r["prompt_n"]) for r in resumed if r.get("prompt_n") is not None]
    return {
        "turns_ok": len(ok),
        "turns_total": len(turns),
        "resumed_ttft_p50_s": percentile(ttft, 50),
        "resumed_ttft_p90_s": percentile(ttft, 90),
        "resumed_prompt_n_p50": percentile(pn, 50),
        "cold_ttft_p50_s": percentile([float(r["ttft_s"]) for r in cold], 50),
        **host,
    }


def decide(summaries: dict[int, dict[str, Any]]) -> dict[str, Any]:
    """The PREREG rule. ``summaries``: cache-ram MiB -> arm summary (with run-level flags).

    An arm is *valid* if every turn returned 200, no Xid was seen, MemAvailable never fell
    below 2 GiB (which stops the arm) and the closing 16-client check passed. Among valid
    arms: choose the smallest whose resumed-turn TTFT p50 <= 1.25x the 8192 arm's and whose
    MemAvailable minimum is >= 4096 MiB. If no valid arm meets the floor, choose 0 and record the TTFT cost. If some valid arm
    meets the floor but none meets the TTFT bound, choose the floor-meeting arm with the
    lowest resumed-turn TTFT p50.
    """
    base = summaries.get(8192, {}).get("resumed_ttft_p50_s")
    valid = {
        mib: s
        for mib, s in summaries.items()
        if s.get("turns_ok") == s.get("turns_total")
        and s.get("xid_delta", 1) == 0
        and s.get("cc16_pass")
        and not s.get("mem_stop")
    }
    floor_ok = {
        mib: s
        for mib, s in valid.items()
        if (s.get("mem_available_min_mib") or 0) >= MEM_FLOOR_MIB
    }
    verdicts: dict[int, str] = {}
    for mib, s in summaries.items():
        p50 = s.get("resumed_ttft_p50_s")
        ratio = (p50 / base) if (p50 is not None and base) else None
        s["ttft_ratio_vs_8192"] = round(ratio, 3) if ratio is not None else None
        if mib not in valid:
            verdicts[mib] = "invalid"
        elif mib not in floor_ok:
            verdicts[mib] = "below-floor"
        elif ratio is None or ratio > TTFT_RATIO_MAX:
            verdicts[mib] = "too-slow"
        else:
            verdicts[mib] = "qualifies"
    qualifying = sorted(m for m, v in verdicts.items() if v == "qualifies")
    if qualifying:
        choice, why = qualifying[0], "smallest qualifying arm"
    elif not floor_ok:
        choice, why = 0, "no valid arm met the MemAvailable floor"
    else:
        choice = min(floor_ok, key=lambda m: floor_ok[m].get("resumed_ttft_p50_s") or float("inf"))
        why = "floor met but no arm within the TTFT bound: lowest TTFT among floor-meeting arms"
    return {"decision_cache_ram": choice, "why": why, "verdicts": verdicts}


# --------------------------------------------------------------------------- I/O (window only)


def _post_json(base: str, path: str, body: dict[str, Any], timeout: float) -> Any:
    req = urllib.request.Request(
        base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def n_tokens(base: str, text: str) -> int:
    return len(_post_json(base, "/tokenize", {"content": text}, 600)["tokens"])


def sized_context(base: str, conv: str, target_tokens: int) -> tuple[str, int]:
    """``code_context`` scaled to about ``target_tokens`` via one probe /tokenize call."""
    probe = 40
    per_func = n_tokens(base, code_context(conv, probe)) / probe
    text = code_context(conv, max(1, int(target_tokens / per_func)))
    return text, n_tokens(base, text)


def stream_turn(base: str, prompt: str, max_tokens: int, timeout: float = 1800) -> dict[str, Any]:
    """One streamed chat turn: client TTFT (first content or reasoning delta) and timings."""
    body = {
        "model": ALIAS,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True,
    }
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    row: dict[str, Any] = {"t_start": t0, "status": None, "ttft_s": None}
    timings: dict[str, Any] = {}
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            row["status"] = r.status
            for raw in r:
                line = raw.decode(errors="replace").strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                chunk = json.loads(line.removeprefix("data:").strip())
                timings = chunk.get("timings") or timings
                for ch in chunk.get("choices") or []:
                    delta = ch.get("delta") or {}
                    if row["ttft_s"] is None and (
                        delta.get("content") or delta.get("reasoning_content")
                    ):
                        row["ttft_s"] = round(time.monotonic() - t0, 3)
    except urllib.error.HTTPError as e:
        row["status"] = e.code
        row["error_body"] = e.read().decode(errors="replace")[:2000]
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        row["error_body"] = repr(e)
    t1 = time.monotonic()
    row |= {
        "wall_s": round(t1 - t0, 3),
        "t_end": t1,
        "prompt_n": timings.get("prompt_n"),
        "prompt_ms": timings.get("prompt_ms"),
        "cache_n": timings.get("cache_n"),
        "predicted_n": timings.get("predicted_n"),
    }
    return row


class HostSampler(threading.Thread):
    """1 s samples: the server's RssAnon, host MemAvailable and swap used."""

    def __init__(self, pid: int, interval: float = 1.0) -> None:
        super().__init__(daemon=True)
        self.pid, self.interval = pid, interval
        self.stop_evt = threading.Event()
        self.rss_peak_kb = 0
        self.mem_min_kb: int | None = None
        self.swap_used_kb: list[int] = []
        self.samples = 0

    def sample(self) -> None:
        try:
            rss = parse_kb(Path(f"/proc/{self.pid}/status").read_text(), "RssAnon") or 0
        except OSError:
            rss = 0
        mi = Path("/proc/meminfo").read_text()
        avail = parse_kb(mi, "MemAvailable") or 0
        swap = (parse_kb(mi, "SwapTotal") or 0) - (parse_kb(mi, "SwapFree") or 0)
        self.rss_peak_kb = max(self.rss_peak_kb, rss)
        self.mem_min_kb = avail if self.mem_min_kb is None else min(self.mem_min_kb, avail)
        self.swap_used_kb.append(swap)
        self.samples += 1

    def run(self) -> None:
        while not self.stop_evt.is_set():
            self.sample()
            self.stop_evt.wait(self.interval)

    def result(self) -> dict[str, Any]:
        sw = self.swap_used_kb or [0]
        return {
            "rss_anon_peak_mib": self.rss_peak_kb // 1024,
            "mem_available_min_mib": (self.mem_min_kb or 0) // 1024,
            "swap_used_start_mib": sw[0] // 1024,
            "swap_used_end_mib": sw[-1] // 1024,
            "swap_delta_mib": (sw[-1] - sw[0]) // 1024,
            "samples": self.samples,
        }


def _run_pair(
    ns: argparse.Namespace, contexts: dict[str, str], pair: list[tuple[str, int]]
) -> list[dict[str, Any]]:
    """Both turns of one step at once, one per slot."""
    out: list[dict[str, Any]] = [{} for _ in pair]

    def go(i: int, conv: str, turn: int) -> None:
        out[i] = stream_turn(ns.base, turn_prompt(contexts[conv], turn), ns.max_tokens)

    threads = [threading.Thread(target=go, args=(i, c, t)) for i, (c, t) in enumerate(pair)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    return out


def cmd_workload(ns: argparse.Namespace) -> dict[str, Any]:
    contexts: dict[str, str] = {}
    ctx_tokens: dict[str, int] = {}
    for c in CONVERSATIONS:
        contexts[c], ctx_tokens[c] = sized_context(ns.base, c, ns.ctx_tokens)
    sampler = HostSampler(ns.pid)
    sampler.start()
    turns: list[dict[str, Any]] = []
    show = ("step", "conv", "turn", "status", "ttft_s", "prompt_n", "cache_n")
    for step, pair in enumerate(schedule()):
        for (c, t), row in zip(pair, _run_pair(ns, contexts, pair), strict=True):
            turns.append({"step": step, "conv": c, "turn": t} | row)
            print(json.dumps({k: turns[-1].get(k) for k in show}), flush=True)
    sampler.stop_evt.set()
    sampler.join()
    host = sampler.result()
    return {"ctx_tokens": ctx_tokens, "turns": turns, "summary": summarize_arm(turns, host)}


def cmd_cc16(base: str, clients: int, json_out: Path | None) -> dict[str, Any]:
    """The check-concurrency judge against the arm (needs the gpumod venv)."""
    import asyncio

    from gpumod.services import concurrency_check

    plan = concurrency_check.CheckPlan(
        base_url=base,
        model=ALIAS,
        clients=clients,
        max_tokens=64,
        concurrency_limit=32,  # routing/llama-swap.yaml concurrencyLimit
        expected_slots=2,  # the code preset's --parallel 2
        slots_url=f"{base}/slots",
    )
    report = asyncio.run(concurrency_check.run_check(plan))
    if json_out is not None:
        json_out.write_text(report.model_dump_json(indent=1))
    print(report.summary_line(), flush=True)
    return {"cc16_pass": report.verdict == "PASS", "cc16_summary": report.summary_line()}


def cmd_decide(path: Path) -> dict[str, Any]:
    """Merge the per-arm rows of results.jsonl (workload + run-level flags) and decide."""
    summaries: dict[int, dict[str, Any]] = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        s = summaries.setdefault(int(row["arm"]), {})
        if row["cmd"] == "workload":
            s.update(row["summary"])
        elif row["cmd"] in ("flags", "cc16"):
            s.update({k: v for k, v in row.items() if k not in ("arm", "cmd", "ts")})
    return {"summaries": summaries, **decide(summaries)}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="gpumod-m8gu cache-ram measurement")
    p.add_argument("cmd", choices=["arm", "workload", "cc16", "flags", "decide"])
    p.add_argument("--arm", type=int, help="cache-ram MiB of the arm (workload, flags)")
    p.add_argument("--cache-ram", type=int, help="arm: the --cache-ram value")
    p.add_argument("--unit", type=Path, help="arm: installed prod unit file")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--print", action="store_true")
    mode.add_argument("--launch", action="store_true")
    p.add_argument("--pid", type=int, help="workload: llama-server MainPID")
    p.add_argument("--base", default="http://127.0.0.1:7145")
    p.add_argument("--ctx-tokens", type=int, default=35000)
    p.add_argument("--max-tokens", type=int, default=32)
    p.add_argument("--xid-delta", type=int, help="flags: kernel Xid delta during the arm")
    p.add_argument(
        "--mem-stop", type=int, default=0, help="flags: 1 if MemAvailable < 2 GiB stopped the arm"
    )
    p.add_argument("--clients", type=int, default=16, help="cc16: concurrent clients")
    p.add_argument("--json-out", type=Path, help="cc16: full check-concurrency report")
    p.add_argument("--out", type=Path)
    p.add_argument("--results", type=Path)
    ns = p.parse_args(argv)
    if ns.cmd == "arm":
        if ns.unit is None or ns.cache_ram is None or not (ns.print or ns.launch):
            p.error("arm needs --unit, --cache-ram and --print or --launch")
        env, args = arm_command(ns.unit.read_text(), ns.cache_ram)
        cmd = systemd_run_argv(ns.cache_ram, env, args)
        if ns.print:
            print(shlex.join(cmd))
            return 0
        return subprocess.run(cmd, check=False).returncode
    if ns.cmd == "decide":
        if ns.results is None:
            p.error("decide needs --results")
        print(json.dumps(cmd_decide(ns.results), indent=1))
        return 0
    if ns.arm is None or ns.out is None:
        p.error(f"{ns.cmd} needs --arm and --out")
    if ns.cmd == "workload":
        if ns.pid is None:
            p.error("workload needs --pid")
        res = cmd_workload(ns)
    elif ns.cmd == "cc16":
        res = cmd_cc16(ns.base, ns.clients, ns.json_out)
    else:  # flags: run-level facts the shell script knows (Xid, MemAvailable stop)
        res = {"xid_delta": ns.xid_delta, "mem_stop": bool(ns.mem_stop)}
    with ns.out.open("a") as f:
        f.write(json.dumps({"arm": ns.arm, "cmd": ns.cmd, "ts": time.time()} | res) + "\n")
    if "summary" in res:
        print(json.dumps(res["summary"]))
    return 1 if ns.cmd == "cc16" and not res["cc16_pass"] else 0


if __name__ == "__main__":
    sys.exit(main())
