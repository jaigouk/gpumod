#!/usr/bin/env python3
"""Artifact validator for the gpumod-erxi.2 gate CHECKs (stdlib only).

Usage: check_rows.py <ac2|ac4|ac5> <report-dir>

Exit 0 iff the artifacts the gate needs exist and are well-formed. Thresholds are NOT
asserted here: the verdict rule lives in REPORT.md (pre-registered) and is applied in
the report; the checker only proves the artifacts carry the numbers the verdict used.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BASELINE_DIR = "docs/benchmarks/20261211_nvdriver_vs_stock"
STANDARD_CHARTS = ("overall.png", "coding_levels.png", "tps.png",
                   "agentworld_domains.png", "agentworld_dimensions.png")
COMPARISON_CHART = "baseline_vs_offsets.png"
MODEL = "qwen38-27b-pi-q4xl-mtp-nb"


def need(cond: object, msg: str) -> None:
    if not cond:
        print(f"FAIL {msg}")
        raise SystemExit(1)


def num(x: object) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def main() -> int:
    mode, d = sys.argv[1], Path(sys.argv[2])
    if mode == "ac2":
        # the run harness writes result JSONs under artifacts/ (baseline dir has them
        # top-level); accept either location
        coding = next((p for p in (d / f"result_{MODEL}.json",
                                   d / "artifacts" / f"result_{MODEL}.json") if p.exists()), None)
        aw = next((p for p in (d / f"result_agentworld_{MODEL}.json",
                               d / "artifacts" / f"result_agentworld_{MODEL}.json") if p.exists()), None)
        need(coding is not None, f"missing result_{MODEL}.json (top-level or artifacts/)")
        need(aw is not None, f"missing result_agentworld_{MODEL}.json (top-level or artifacts/)")
        need(coding.exists(), f"missing {coding}")
        need(aw.exists(), f"missing {aw}")
        c = json.load(open(coding))
        need(len(c.get("iterations", [])) == 15,
             f"coding JSON has {len(c.get('iterations', []))} iterations, expected 15")
        a = json.load(open(aw))
        need(len(a.get("records", [])) >= 14,
             f"agentworld JSON has {len(a.get('records', []))} records, expected >= 14")
        report = (d / "REPORT.md").read_text()
        need(BASELINE_DIR in report,
             "REPORT.md does not reference the committed baseline dir")
        need("not re-run" in report or "never re-run" in report,
             "REPORT.md does not state the baseline is not re-run")
        print(f"ac2 ok: coding iters={len(c['iterations'])} aw records={len(a['records'])} "
              f"baseline referenced: {BASELINE_DIR}")
    elif mode == "ac4":
        report = (d / "REPORT.md").read_text()
        # TL;DR table header must put the Prefill column BEFORE TPS
        header_row = ""
        for line in report.splitlines():
            if line.startswith("| Arm") or line.startswith("| Arm "):
                header_row = line
                break
        need(header_row, "no TL;DR '| Arm |' header row found")
        cols = [c.strip().lower() for c in header_row.strip("|").split("|")]
        need("prefill" in "".join(cols), f"TL;DR header has no prefill column: {header_row}")
        prefill_idx = next(i for i, c in enumerate(cols) if "prefill" in c)
        tps_idx = next((i for i, c in enumerate(cols) if "tps" in c), None)
        if tps_idx is not None:
            need(prefill_idx < tps_idx, f"prefill column must come before TPS: {header_row}")
        rows = [l for l in report.splitlines() if l.startswith("|") and "baseline" in l.lower()]
        need(len(rows) >= 1, "TL;DR table has no baseline row")
        print(f"ac4 ok: prefill col idx={prefill_idx} (tps idx={tps_idx}) "
              f"baseline rows={len(rows)}")
    elif mode == "ac5":
        charts = d / "charts"
        for name in (COMPARISON_CHART,) + STANDARD_CHARTS:
            need((charts / name).exists(), f"missing chart {name}")
        print("ac5 ok: comparison + standard charts present: "
              + ", ".join((COMPARISON_CHART,) + STANDARD_CHARTS))
    else:
        print(f"unknown mode {mode}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
