#!/usr/bin/env python3
"""gpumod-etq5.4 — stock vs nvdriver comparison chart (same model, same harness).

STOCK = committed 20261204 run (docs/benchmarks/20261204_qwen4_35b_a3b_vs_qwen38pi/),
NVDRIVER = this run. Bars are relative to stock (=1.0) so metrics with different
units share one axis; the % label is the delta. Prefill improvement (x2.5) is the
headline (the real win); decode TPS is the pre-registered decision metric.
"""

import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
STOCK_DIR = OUT.parent / "20261204_qwen4_35b_a3b_vs_qwen38pi"

plt.rcParams.update({"figure.figsize": (9.5, 5), "font.size": 10})


def coding_metrics(result_path):
    d = json.load(open(result_path))
    its = d["iterations"]
    tps = d["summary"]["tps"]["mean"]                      # per-iteration mean decode
    prefill = (sum(l["prompt_tokens"] for i in its for l in i["levels"])
               / (sum(l["prompt_ms"] for i in its for l in i["levels"]) / 1000))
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


s_coding = coding_metrics(STOCK_DIR / "result_qwen38-27b-pi-q4xl-mtp-nb.json")
n_coding = coding_metrics(OUT / "result_qwen38-27b-pi-q4xl-mtp-nb.json")
s_aw = aw_metrics(STOCK_DIR / "result_agentworld_qwen38-27b-pi-q4xl-mtp-nb.json")
n_aw = aw_metrics(OUT / "result_agentworld_qwen38-27b-pi-q4xl-mtp-nb.json")

# label, stock value, nvdriver value, lower-is-better
METRICS = [
    ("Coding prefill t/s", s_coding[1], n_coding[1], False),
    ("Coding decode TPS\n(pre-registered metric)", s_coding[0], n_coding[0], False),
    ("AW prefill t/s", s_aw[0], n_aw[0], False),
    ("AW decode t/s", s_aw[1], n_aw[1], False),
    ("Coding score", s_coding[3], n_coding[3], False),
    ("Coding Tc (s)", s_coding[2], n_coding[2], True),
]

labels = [m[0] for m in METRICS]
rel = [(n / s if s else 0) for _, s, n, _ in METRICS]

fig, (ax, ax2) = plt.subplots(1, 2, width_ratios=[3, 1], figsize=(11.5, 5))

colors = ["#2e8b57" if (r > 1) != lower else "#c96a6a" for r, (_, _, _, lower) in zip(rel, METRICS)]
bars = ax.barh(range(len(rel)), rel, color=colors)
ax.axvline(1.0, color="k", lw=1)
ax.set_yticks(range(len(labels)), labels)
ax.invert_yaxis()
ax.set_xlabel("relative to stock nvidia.ko (stock = 1.0)")
ax.set_title("nvdriver (nvidia_rs.ko) vs stock — same model, same harness\n(green = better, red = worse)")
for i, (r, (_, s, n, _)) in enumerate(zip(rel, METRICS)):
    ax.text(max(r, 1.0) + 0.03, i, f"{r:.2f}x  ({s:.4g} → {n:.4g})", va="center", fontsize=9)
ax.set_xlim(0, max(rel) * 1.45)

ax2.bar(["stock", "nvdriver"], [s_coding[1], n_coding[1]], color=["#999", "#2e8b57"])
ax2.set_title("Coding prefill t/s\n(absolute)")
for i, v in enumerate([s_coding[1], n_coding[1]]):
    ax2.text(i, v * 1.02, f"{v:.1f}", ha="center", fontsize=10)
ax2.set_ylim(0, n_coding[1] * 1.15)

fig.tight_layout()
dest = OUT / "charts" / "stock_vs_nvdriver.png"
fig.savefig(dest, dpi=150)
print(dest)


def fmt(v):
    return f"{v:.4g}"


rows = []
for (label, s, n, lower) in METRICS:
    rows.append(f"{label.replace(chr(10), ' ')}: {fmt(s)} -> {fmt(n)} ({n / s:.3f}x)")
print("\n".join(rows), file=sys.stderr)
