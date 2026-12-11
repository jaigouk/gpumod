#!/usr/bin/env python3
"""gpumod-erxi.2 — N-arm comparison chart: committed baseline vs fresh arm(s).

Generalizes the 20261211 make_comparison_chart.py (which hardcoded a stock/nvdriver
pair) to N arms: ARMS is a list of (label, report-dir) and every bar is computed in the
loop. The baseline arm is charted at its absolute values; each fresh arm's bars are
relative to the baseline (=1.0) so metrics with different units share one axis.
Same metric set and same extraction as the 20261211 chart (same result-JSON schema).
"""

import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent

# Arms in chart order: the committed baseline FIRST (=1.0), then the fresh arm(s).
# Baseline: docs/benchmarks/20261211_nvdriver_vs_stock/ (committed 2026-12-11, referenced
# not re-run). The erxi.1 smoke adopted no -ub rung, so there is exactly one fresh arm.
ARMS = [
    ("BASELINE 20261211", OUT.parent / "20261211_nvdriver_vs_stock"),
    # this run's harness wrote the result JSONs under artifacts/
    ("OFFSETS (erxi.2)", OUT / "artifacts"),
]

plt.rcParams.update({"font.size": 10})

MODEL = "qwen38-27b-pi-q4xl-mtp-nb"   # one model throughout the wave


def coding_metrics(result_path):
    d = json.load(open(result_path))
    its = d["iterations"]
    tps = d["summary"]["tps"]["mean"]                      # per-iteration mean decode
    # gpumod-72a9: COLD prefill — cached_tokens==0 samples only (cache-hit
    # samples carry ~0 evaluated tokens but cache-lookup prompt_ms; the old
    # all-samples ratio tracked cache-miss count, not prefill speed). None
    # cached_tokens (no cache_n in that build) keeps legacy semantics.
    cold = [l for i in its for l in i["levels"]
            if (l.get("cached_tokens") or 0) == 0 and l.get("prompt_tokens") is not None
            and l.get("prompt_ms")]
    # gpumod-72a9 review P2: an arm with zero cold samples (legacy-only build
    # without cache_n) has no cold prefill to chart — fall back to the legacy
    # all-samples ratio, same semantics the metric itself keeps for None.
    if not cold:
        cold = [l for i in its for l in i["levels"]
                if l.get("prompt_tokens") is not None and l.get("prompt_ms")]
    prefill = (sum(l["prompt_tokens"] for l in cold)
               / (sum(l["prompt_ms"] for l in cold) / 1000))
    tc = statistics.mean(l["duration_seconds"] for i in its for l in i["levels"])
    score = statistics.mean(i["total_score"] for i in its)
    return tps, prefill, tc, score


def aw_metrics(result_path):
    d = json.load(open(result_path))
    recs = d["records"]
    decode = (sum(r.get("completion_tokens") or 0 for r in recs)
              / (sum(r.get("predicted_ms") or 0 for r in recs) / 1000))
    prefill = (sum(r.get("prompt_n") or 0 for r in recs)
               / (sum(r.get("prompt_ms") or 0 for r in recs) / 1000))
    overall = d["summary"]["overall"]["mean"]
    return prefill, decode, overall


vals = {}  # arm index -> {"coding": (...), "aw": (...)}
for label, d in ARMS:
    coding = d / f"result_{MODEL}.json"
    aw = d / f"result_agentworld_{MODEL}.json"
    for p in (coding, aw):
        if not p.exists():
            raise SystemExit(f"missing result JSON: {p}")
    vals[label] = {"coding": coding_metrics(coding), "aw": aw_metrics(aw)}

base_label = ARMS[0][0]
b = vals[base_label]

# (label, baseline value, values in ARMS order, lower-is-better)
METRICS = [
    ("Coding prefill t/s", b["coding"][1], [vals[l]["coding"][1] for l, _ in ARMS], False),
    ("Coding decode TPS", b["coding"][0], [vals[l]["coding"][0] for l, _ in ARMS], False),
    ("AW prefill t/s", b["aw"][0], [vals[l]["aw"][0] for l, _ in ARMS], False),
    ("AW decode t/s", b["aw"][1], [vals[l]["aw"][1] for l, _ in ARMS], False),
    ("Coding score", b["coding"][3], [vals[l]["coding"][3] for l, _ in ARMS], False),
    ("Coding Tc (s)", b["coding"][2], [vals[l]["coding"][2] for l, _ in ARMS], True),
]

n_groups = len(METRICS)
n_arms = len(ARMS)
group_w = 0.8 / n_arms
x = list(range(n_groups))

fig, ax = plt.subplots(figsize=(11.5, 5))
for a in range(n_arms):
    rs = [(METRICS[gi][2][a] / METRICS[gi][1]) if METRICS[gi][1] else 0
          for gi in range(n_groups)]
    xs = [xi + (a - (n_arms - 1) / 2) * group_w for xi in x]
    if a == 0:
        color = "#999999"
    else:
        color = ["#2e8b57" if (r > 1) != METRICS[gi][3] else "#c96a6a"
                 for gi, r in enumerate(rs)]
    ax.bar(xs, rs, width=group_w * 0.9, color=color, label=ARMS[a][0])
    for xi, gi, r in zip(xs, range(n_groups), rs):
        bval, v = METRICS[gi][1], METRICS[gi][2][a]
        if a == 0:
            ax.text(xi, r + 0.02, f"{bval:.4g}", ha="center", fontsize=8)
        else:
            ax.text(xi, max(r, 1.0) + 0.03, f"{r:.3f}x ({bval:.4g}→{v:.4g})",
                    ha="center", fontsize=7)

ax.axhline(1.0, color="k", lw=1)
ax.set_xticks(x, [m[0].replace("\n", " ") for m in METRICS])
ax.set_ylabel(f"relative to {base_label} (= 1.0)")
ax.set_title("clock-offset tier (gpc=180/mem=1500) vs the 20261211 nvdriver baseline\n"
             "same model, same harness — green = better, red = worse")
ax.legend(loc="lower right", fontsize=9)
ax.set_ylim(0, max(max((m[2][a] / m[1]) if m[1] else 0 for m in METRICS)
                   for a in range(n_arms)) * 1.35 + 0.1)

fig.tight_layout()
dest = OUT / "charts" / "baseline_vs_offsets.png"
fig.savefig(dest, dpi=150)
print(dest)


def fmt(v):
    return f"{v:.4g}"


for a in range(1, n_arms):
    print(f"[{ARMS[a][0]}]", file=sys.stderr)
    for (label, bval, arm_vals, lower) in METRICS:
        v = arm_vals[a]
        print(f"{label.replace(chr(10), ' ')}: {fmt(bval)} -> {fmt(v)} ({v / bval:.3f}x)",
              file=sys.stderr)
