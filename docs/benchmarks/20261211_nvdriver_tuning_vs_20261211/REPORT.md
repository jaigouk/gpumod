# Clock-offset tier (gpc=180/mem=1500) vs the 20261211 nvdriver baseline — qwen38-27b-pi-q4xl-mtp on the eGPU host (RTX 4090, Gen1)

> **Status: PRE-REGISTRATION — written 2026-12-11 BEFORE the first artifact of this run was
> produced.** The verdict rule below is copied verbatim from beads ticket `gpumod-erxi.2`
> (groomed 2026-12-11, before this run was launched; the smoke `gpumod-erxi.1` closed with
> the arm set resolved to OFFSETS only before this file was written). No threshold will be
> changed after any arm's numbers are seen. This file is committed before/with the first
> `artifacts/` JSON so the order is provable in git history (pattern: etq5.4 commits
> `4ef2f7e` → `85e1816`).

## Benchmark design

Single fresh arm. The baseline is the **committed 20261211 NVDRIVER arm**
(`docs/benchmarks/20261211_nvdriver_vs_stock/`: coding prefill 76.1 t/s, decode 75.70 t/s,
AgentWorld 53.6, coding 100.0 75/75) — **referenced, never re-run**. The smoke
(`gpumod-erxi.1`, closed 2026-12-11) adopted **no `-ub` rung** (ub1024 rejected: prefill
−3.5% AND guard trip `vram_free_lt_500_30s(483)`; ub2048 rejected: cudaMalloc OOM at load)
and **adopted the moderate offset tier** as a kernel-module setting, so the arm list is
**OFFSETS only** — no UB arm, no COMBINED arm.

The OFFSETS arm runs the SAME model (`qwen38-27b-pi-q4xl-mtp-nb` bench twin, llama.cpp
v1.1.1, :7128), SAME harness (15-iter coding L1-L5 + AgentWorld n=14, opus judge, 32768
gen tokens), SAME preset — the **only intended variable** is the offset tier
(`disable_cuda_p2=1 gpc_clk_offset_mhz=180 mem_clk_offset_mhz=1500`) applied via temp
modprobe conf + `update-initramfs -u` + reboot (module unload is permanently blocked —
erxi.1 finding), and verified via `/proc/driver/nvidia/gpus/0000:01:00.0/registry`
(Gpc=180/Mem=1500) before the arm's first load; idle nvidia-smi clocks do NOT show
offsets. The offsets were adopted in the smoke on integrity/soak/revert evidence, not on
benchmark numbers; this run measures their throughput effect.

## Pre-registered verdict rule (verbatim from gpumod-erxi.2)

- Metric: mean coding prefill t/s over 15 iterations (token-weighted, same
  computation as the baseline report).
- ADOPT a config iff mean_prefill(config) > 1.05 x mean_prefill(baseline)
  (bar = 1.05 x 76.1 = 79.9 t/s), AND coding score >= baseline score - 1.0
  (100.0 - 1.0), AND mean decode TPS >= 0.95 x baseline (>= 71.9), AND
  AgentWorld mean >= 0.90 x baseline (>= 48.2; the [40,75] band cited at
  design time was the 20261204 STOCK run's CI, not this baseline's — groom
  correction). If multiple arms qualify, the highest prefill wins;
  TIE (within +-5% of each other) -> the simpler config (fewer changes).
- |delta| <= 5% or worse on prefill -> KEEP baseline config. No threshold
  changes after the first arm's numbers are seen.
- Combined-arm ADOPT requires every guardrail too.

Threshold arithmetic (computed from the committed baseline BEFORE the new run):
mean coding prefill(baseline, 20261211, n=15) = 76.1 t/s → **ADOPT bar = 1.05 × 76.1 = 79.9 t/s**.
Guardrails: coding ≥ 100.0 − 1.0 = **99.0**; decode ≥ 0.95 × 75.70 = **71.9 t/s**;
AgentWorld ≥ 0.90 × 53.6 = **48.2**. (Single fresh arm ⇒ the "multiple qualifiers → highest
prefill" and "COMBINED" clauses have no work to do this run; they stay quoted verbatim.)

## Setup

- Harness: `run_bench.sh` in this dir (copy of the etq5.4 script; changes: OUT,
  offsets-active registry precondition, retargeted caveats/title/reminder).
- Result JSONs land in `artifacts/` (naming identical to the baseline run:
  `result_qwen38-27b-pi-q4xl-mtp-nb.json`, `result_agentworld_...json`).
- Arm precondition: registry shows `GpcClkOffsetMhz=180` / `MemClkOffsetMhz=1500`
  (hard-died in the harness otherwise); integrity `32 10` PASS 0 bad bytes before load;
  blank-mode exclusivity + prod block + contamination watchdog + restore of the
  pre-window state (mode blank + prod :7121 running).
- Post-window revert (operator, sudo): delete the temp offsets conf + initramfs rebuild +
  reboot; registry back to 0/0; prod :7121 healthy.

## TL;DR

(filled in AFTER the arm's numbers are seen — rule above decides, applied mechanically)

| Arm | Config delta | Prefill t/s | Coding | σ | TPS | AgentWorld | Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| BASELINE (20261211, committed) | nvdriver, no offsets | 76.1 | 100.0 | 0.00 | 75.70 | 53.6 | baseline |
| OFFSETS (this run) | + gpc=180/mem=1500 | — | — | — | — | — | — |

## Verdict

(pending the arm — the rule fires mechanically; no threshold changes post-first-arm)

## Charts

(relative-to-baseline chart + standard charts over ALL arms incl. baseline — added after
the arm; generated from the committed result JSONs by `make_comparison_chart.py` and
`scripts/run_benchmarks.py` with label-patched JSON copies, method of etq5.4 commit
`657be5f`.)
