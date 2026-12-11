#!/usr/bin/env python3
"""Row validator for the gpumod-erxi.1 smoke gate CHECKs (stdlib only).

Usage: check_rows.py <ac1|ac2|ac3|ac5> <smoke-dir>

Reads probes.jsonl from the smoke dir and prints one line per evidence row.
Exit 0 iff the gate's rows exist and are well-formed. Numbers are echoed, never
asserted against thresholds here: thresholds live in the ticket's pre-written
verdict rule and are applied in the report, not re-derived in the checker.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def rows(d: Path) -> list[dict]:
    out = []
    for line in (d / "probes.jsonl").read_text().splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def need(cond: object, msg: str) -> None:
    if not cond:
        print(f"FAIL {msg}")
        raise SystemExit(1)


def num(x: object) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def main() -> int:
    mode, d = sys.argv[1], Path(sys.argv[2])
    rs = rows(d)
    if mode == "ac1":
        for label in ("cold", "warm"):
            hit = [r for r in rs if r.get("label") == label and r.get("status") == "ok"]
            need(hit, f"no ok row labelled {label} in probes.jsonl")
            r = hit[0]
            need(num(r.get("load_s")), f"{label} row missing numeric load_s")
            print(f"ac1 {label}: load_s={r['load_s']}")
    elif mode == "ac2":
        for label, ub in (("ub512", ""), ("ub1024", "1024"), ("ub2048", "2048")):
            hit = [r for r in rs if r.get("label") == label]
            need(hit, f"no row labelled {label}")
            r = hit[0]
            st = str(r.get("status", ""))
            need(st == "ok" or st.startswith("guard:") or st == "load_fail",
                 f"{label} status {st!r} neither ok, guard nor load_fail")
            if st == "load_fail":
                need(int(r.get("oom_lines", 0)) > 0, f"{label} load_fail without oom evidence")
            need(num(r.get("vram_free_mb")), f"{label} missing vram_free_mb")
            need(r.get("ub") == ub, f"{label} ub={r.get('ub')!r} expected {ub!r}")
            print(f"ac2 {label}: status={st} vram_free_mb={r['vram_free_mb']} "
                  f"vram_peak_mb={r.get('vram_peak_mb')}")
    elif mode == "ac3":
        survivors = []
        for r in rs:
            sm, nd = r.get("smoke"), r.get("needles")
            if not isinstance(sm, dict) or not isinstance(nd, list) or not nd:
                continue
            need(all(isinstance(n, dict) and n.get("found") for n in nd),
                 f"{r.get('label')} needle miss")
            need(num(sm.get("prefill_tps")), f"{r.get('label')} missing prefill_tps")
            survivors.append(r)
        need(survivors, "no row with smoke prefill + passing needles")
        base = next((r for r in survivors if r.get("label") == "ub512"), None)
        need(base, "ub512 row missing prefill reference")
        b = base["smoke"]["prefill_tps"]
        for r in survivors:
            gain = r["smoke"]["prefill_tps"] / b - 1
            print(f"ac3 {r['label']}: prefill_tps={r['smoke']['prefill_tps']:.1f} "
                  f"vs_ub512={gain:+.1%} needles={len(r['needles'])}pass")
    elif mode == "ac5":
        adopted = [r for r in rs if r.get("adopted")]
        need(adopted, "no adopted rows in probes.jsonl")
        for r in adopted:
            sm = r.get("smoke") or {}
            need(num(sm.get("prefill_tps")), f"{r.get('label')} adopted without prefill_tps")
            need(num(r.get("vram_free_mb")), f"{r.get('label')} adopted without vram_free_mb")
            print(f"ac5 {r['label']}: prefill_tps={sm['prefill_tps']:.1f} "
                  f"vram_free_mb={r['vram_free_mb']}")
    else:
        print(f"unknown mode {mode}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
