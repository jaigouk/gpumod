#!/usr/bin/env python3
"""Verdict for the DeepSeek-V4.1-Flash spike (gpumod-jzmv, D4).

Reads thresholds from the single fenced json block in PREREG.md and rows from
artifacts/probes.jsonl (Pydantic, extra="forbid" on both sides).

  --selftest        run the fixture assertions (TDD entry point; no row files read)
  --check-rows FILE validate every row against the schema + cross-row rules, exit 1 on any violation
  FILE              compute and print "VERDICT: <V> GO=<yes|no>" and "P2_UNBLOCK=<yes|no>"
"""

from __future__ import annotations

import contextlib
import io
import json
import re
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError

BUNDLE = Path(__file__).resolve().parent
ART = BUNDLE / "artifacts"


# ---------------------------------------------------------------- thresholds


class CandidateThresholds(BaseModel):
    model_config = ConfigDict(extra="forbid")
    decode_tps_min: float
    ttft_2k_s_max: float
    min_memavail_mib_min: float
    max_sampler_gap_s_max: float


class DeskKill(BaseModel):
    model_config = ConfigDict(extra="forbid")
    optimistic_tps_max: float


class P2Unblock(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tandem_vs_llamacpp_ratio: float
    projected_tps_min: float


class PreregThresholds(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ctx_target: int
    ctx_fallback: int
    candidate: CandidateThresholds
    verdict_order: list[str]
    go_requires: str
    desk_kill: DeskKill
    p2_unblock: P2Unblock


def load_thresholds(prereg_path: Path | None = None) -> PreregThresholds:
    text = (prereg_path or BUNDLE / "PREREG.md").read_text()
    blocks = re.findall(r"```json\n(.*?)\n```", text, re.DOTALL)
    if len(blocks) != 1:
        raise SystemExit(f"expected exactly one fenced json block in {prereg_path or 'PREREG.md'}")
    return PreregThresholds.model_validate_json(blocks[0])


# ---------------------------------------------------------------- row models


class Desk0Row(BaseModel):
    model_config = ConfigDict(extra="forbid")
    probe: Literal["DESK0"]
    prereg_sha256: str
    killed: bool
    optimistic_tps: float | None
    bytes_per_token_b: float
    ssd_seq_mbps: float
    h: float
    cache_mib: float
    routed_expert_bytes: float
    engram_row_bytes: float
    measured_at: str
    ssd_under_download_contention: bool


class ProbeRow(BaseModel):
    model_config = ConfigDict(extra="forbid")
    probe: Literal["P1", "P1b", "P1-IQ1M"]
    engine: str
    bin_version: str
    flags: str
    ctx: int
    quant: str
    prereg_sha256: str
    load_ok: bool
    health_ok: bool
    load_s: float
    coherent: bool
    decode_tps: float
    decode_tps_reps: list[float]
    prefill_tps: float
    ttft_2k_s: float
    prompt_n: int
    peak_vram_mib: float
    min_memavail_mib: float
    swap_used_delta_mib: float
    ssd_read_mbps: float
    max_sampler_gap_s: float
    guard: str
    load_log: str
    peak_psi_io_full: float
    peak_psi_mem_full: float
    env_retry: bool = False


Row = Desk0Row | ProbeRow


def parse_rows(path: Path) -> list[Row]:
    rows: list[Row] = []
    for i, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        raw = json.loads(line)
        probe = raw.get("probe")
        cls = Desk0Row if probe == "DESK0" else ProbeRow
        try:
            rows.append(cls.model_validate(raw))
        except ValidationError as e:
            raise SystemExit(f"{path}:{i}: row {probe} invalid: {e}") from e
    return rows


# ---------------------------------------------------------------- verdict


def row_verdict(row: ProbeRow, th: PreregThresholds) -> str:
    if row.guard != "none" or not (row.load_ok and row.health_ok and row.coherent):
        return "NOT-RUNNABLE"
    c = th.candidate
    is_cand = (
        row.ctx == th.ctx_target
        and row.decode_tps >= c.decode_tps_min
        and row.ttft_2k_s <= c.ttft_2k_s_max
        and row.min_memavail_mib >= c.min_memavail_mib_min
        and row.max_sampler_gap_s <= c.max_sampler_gap_s_max
    )
    return "CANDIDATE" if is_cand else "RUNNABLE-NOT-USABLE"


def effective_rows(rows: list[Row]) -> list[Row]:
    """env_retry rows replace the pre-reboot row for the same probe."""
    retried = {r.probe for r in rows if isinstance(r, ProbeRow) and r.env_retry}
    return [
        r for r in rows if not (isinstance(r, ProbeRow) and r.probe in retried and not r.env_retry)
    ]


def compute_verdict(rows: list[Row], th: PreregThresholds) -> tuple[str, str, str | None]:
    """Return (verdict, go, p2_unblock_base)."""
    rows = effective_rows(rows)
    desk0 = next((r for r in rows if isinstance(r, Desk0Row)), None)
    probes = [r for r in rows if isinstance(r, ProbeRow)]
    if not probes:
        verdict = "NOT-RUNNABLE"  # DESK0 killed row alone, or nothing measured
    else:
        order = th.verdict_order
        verdict = min((row_verdict(r, th) for r in probes), key=order.index)
    go = "yes" if verdict == th.go_requires else "no"

    base: str | None
    if probes:
        measured = [r for r in probes if r.guard == "none" and r.health_ok and r.coherent]
        base = f"{max(r.decode_tps for r in measured):.6f}" if measured else None
    else:
        base = (
            f"{desk0.optimistic_tps:.6f}" if desk0 and desk0.optimistic_tps is not None else None
        )
    return verdict, go, base


def p2_unblock(verdict: str, base: str | None, th: PreregThresholds) -> str:
    ratio = th.p2_unblock.tandem_vs_llamacpp_ratio
    floor = th.p2_unblock.projected_tps_min
    if verdict == "CANDIDATE" or base is None:
        return "no"
    return "yes" if float(base) * ratio >= floor else "no"


# ---------------------------------------------------------------- cross-row checks


def check_rows(path: Path, pinned_hash: str | None = None) -> int:
    th = load_thresholds()
    pinned = (
        pinned_hash if pinned_hash is not None else (ART / "prereg.sha256").read_text().split()[0]
    )
    rows = parse_rows(path)
    if not rows:
        raise SystemExit(f"{path}: no rows")
    bad = [f"{r.probe}: prereg hash not pinned" for r in rows if r.prereg_sha256 != pinned]
    probes = [r for r in rows if isinstance(r, ProbeRow)]
    retry_counts: dict[str, int] = {}
    for r in probes:
        if r.env_retry:
            retry_counts[r.probe] = retry_counts.get(r.probe, 0) + 1
    bad += [f"{p}: more than one env_retry row" for p, n in retry_counts.items() if n > 1]

    by_probe: dict[str, list[ProbeRow]] = {}
    for r in probes:
        by_probe.setdefault(r.probe, []).append(r)
    # P1b present iff P1 has health_ok and ttft_2k_s > 120.
    p1_rows = by_probe.get("P1", [])
    p1b_present = bool(by_probe.get("P1b"))
    p1_cond = any(r.health_ok and r.ttft_2k_s > th.candidate.ttft_2k_s_max for r in p1_rows)
    if p1b_present and not p1_cond:
        bad.append("P1b present but its pre-registered condition does not hold")
    if p1_cond and not p1b_present:
        bad.append("P1 met the P1b condition but no P1b row exists")
    # A ctx-fallback row exists only if the ctx_target row for that probe failed on memory.
    for pname, prows in by_probe.items():
        for r in prows:
            if r.ctx != th.ctx_fallback:
                continue
            target = [x for x in prows if x.ctx == th.ctx_target and x.env_retry == r.env_retry]
            if not target or not any(not x.load_ok for x in target):
                bad.append(
                    f"{pname}: ctx {r.ctx} fallback row without a failed ctx {th.ctx_target} row"
                )

    if bad:
        for b in bad:
            print(f"ROWCHECK-FAIL {b}", file=sys.stderr)
        raise SystemExit(1)
    return 0


# ---------------------------------------------------------------- selftest


def make_row(**over: object) -> ProbeRow:
    base: dict = {
        "probe": "P1",
        "engine": "llamacpp",
        "bin_version": "v1.1.1",
        "flags": "-ngl 999 --fit on --lazy-mode on",
        "ctx": 163840,
        "quant": "IQ2_XXS",
        "prereg_sha256": "a" * 64,
        "load_ok": True,
        "health_ok": True,
        "load_s": 900.0,
        "coherent": True,
        "decode_tps": 6.0,
        "decode_tps_reps": [5.9, 6.0, 6.1],
        "prefill_tps": 20.0,
        "ttft_2k_s": 100.0,
        "prompt_n": 2048,
        "peak_vram_mib": 23000.0,
        "min_memavail_mib": 3000.0,
        "swap_used_delta_mib": 0.0,
        "ssd_read_mbps": 3000.0,
        "max_sampler_gap_s": 6.0,
        "guard": "none",
        "load_log": "n-cpu-moe=64/384",
        "peak_psi_io_full": 1.0,
        "peak_psi_mem_full": 0.5,
        "env_retry": False,
    }
    base.update(over)
    return ProbeRow.model_validate(base)


def make_desk0(killed: bool = True, optimistic_tps: float | None = 2.0) -> Desk0Row:
    return Desk0Row.model_validate(
        {
            "probe": "DESK0",
            "prereg_sha256": "a" * 64,
            "killed": killed,
            "optimistic_tps": optimistic_tps,
            "bytes_per_token_b": 2.06e9,
            "ssd_seq_mbps": 6445.0,
            "h": 0.46,
            "cache_mib": 57678.0,
            "routed_expert_bytes": 1.32e11,
            "engram_row_bytes": 144.0,
            "measured_at": "2026-12-14T00:00:00+00:00",
            "ssd_under_download_contention": True,
        }
    )


def selftest() -> int:
    th = load_thresholds()  # also proves the real PREREG.md parses
    pinned_hash = "a" * 64
    assert th.ctx_target == 163840
    assert th.go_requires == "CANDIDATE"

    def expect(rows: list[Row], verdict: str, go: str, p2: str | None = None) -> None:
        v, g, base = compute_verdict(rows, th)
        assert f"{v} {g}" == f"{verdict} {go}", f"got {v} {g}, want {verdict} {go}"
        if p2 is not None:
            assert p2_unblock(v, base, th) == p2, f"got P2 {p2_unblock(v, base, th)}, want {p2}"

    expect([make_row(prereg_sha256=pinned_hash)], "CANDIDATE", "yes", "no")
    # decode-only miss -> RUNNABLE-NOT-USABLE; measured base feeds P2 (4.9 x 1.9 >= 5.0)
    expect([make_row(decode_tps=4.9)], "RUNNABLE-NOT-USABLE", "no", "yes")
    # guard trip -> NOT-RUNNABLE
    expect([make_row(guard="memavail")], "NOT-RUNNABLE", "no", "no")
    # ctx 32768 otherwise-passing row caps at RUNNABLE-NOT-USABLE, never CANDIDATE
    expect([make_row(ctx=32768)], "RUNNABLE-NOT-USABLE", "no")
    # DESK0 killed row alone -> NOT-RUNNABLE, P2 from the desk estimate (2.0 x 1.9 < 5.0)
    expect([make_desk0(killed=True, optimistic_tps=2.0)], "NOT-RUNNABLE", "no", "no")
    # desk estimate above the P2 floor
    expect([make_desk0(killed=True, optimistic_tps=2.7)], "NOT-RUNNABLE", "no", "yes")
    # best-of rule: P1b CANDIDATE wins over P1 RUNNABLE-NOT-USABLE
    expect(
        [make_row(decode_tps=4.9), make_row(probe="P1b", decode_tps=5.5)],
        "CANDIDATE",
        "yes",
    )
    # env_retry row replaces the pre-reboot row
    expect(
        [
            make_row(guard="oom"),
            make_row(env_retry=True),
        ],
        "CANDIDATE",
        "yes",
    )

    # cross-row rejections via check_rows on temp files
    import tempfile

    def check_rejects(rows: list[dict]) -> bool:
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
            tmp = Path(f.name)
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                check_rows(tmp, pinned_hash=pinned_hash)
        except SystemExit:
            return True
        finally:
            tmp.unlink(missing_ok=True)
        return False

    # P1b without its pre-registered condition must be rejected.
    assert check_rejects(
        [make_row(ttft_2k_s=100.0).model_dump(), make_row(probe="P1b").model_dump()]
    )
    # ctx-fallback row without a failed ctx-target row must be rejected.
    assert check_rejects([make_row(ctx=32768).model_dump()])
    # unpinned hash must be rejected.
    assert check_rejects([make_row(prereg_sha256="b" * 64).model_dump()])
    # a valid P1 row passes.
    assert not check_rejects([make_row(prereg_sha256=pinned_hash).model_dump()])
    # extra-key row fails schema validation.
    try:
        ProbeRow.model_validate({**make_row().model_dump(), "unexpected_key": 1})
        raised = False
    except ValidationError:
        raised = True
    assert raised

    print("SELFTEST OK")
    return 0

    print("SELFTEST OK")
    return 0


def main() -> int:
    argv = sys.argv[1:]
    if argv and argv[0] == "--selftest":
        return selftest()
    if argv and argv[0] == "--check-rows":
        if len(argv) != 2:
            raise SystemExit("usage: verdict.py --check-rows probes.jsonl")
        return check_rows(Path(argv[1]))
    if len(argv) != 1:
        raise SystemExit("usage: verdict.py [--selftest | --check-rows FILE | FILE]")
    path = Path(argv[0])
    rows = parse_rows(path)
    th = load_thresholds()
    verdict, go, base = compute_verdict(rows, th)
    print(f"VERDICT: {verdict} GO={go}")
    print(f"P2_UNBLOCK={p2_unblock(verdict, base, th)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
