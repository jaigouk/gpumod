# REPORT — gpumod-72a9 corrected-metric re-verdict (cold prefill) — 2026-12-11

**What this is.** The erxi.2 verdict (KEEP baseline) fired on a defective metric. This
report re-registers the verdict rule under the corrected metric and then applies it
mechanically. The rule and its bars are committed BEFORE the recomputed verdict is
written into this file; commit order is provable via git log (same pattern as erxi.2's
`caff6a6` → `9597fdb`).

## Why the metric was corrected (recap, from the committed evidence)

Registered erxi.2 metric: `Σprompt_tokens / Σprompt_ms` over all 75 level-samples.
`Σprompt_ms` is ~constant across runs (34 599.8 ms baseline vs 34 802.4 ms OFFSETS,
+0.6%) while `Σprompt_tokens` is decided by how many L4 iterations MISS the server
prompt cache (7 of 15 baseline vs 4 of 15 OFFSETS; cache-hit samples contribute ~4
tokens each at ~473 ms lookup overhead). The metric tracked cache-miss count, not
prefill speed, and the baseline bar (76.1) inherited the same defect. Reviewer-
verified (gpumod-erxi.2 review): the L4 fixture is byte-stable across runs; only
server cache state varies.

## Corrected metric (pre-registered, verbatim)

- Metric: **cold coding prefill t/s** — over level-samples with `cached_tokens == 0`
  only: `Σprompt_tokens / Σprompt_ms * 1000`. Cold samples are real prefill work, so
  the ratio does not depend on how many cold samples a run happens to produce.
  Samples from builds that do not report `cache_n` (`cached_tokens` is None) keep
  the legacy all-samples semantics explicitly, not silently.
- ADOPT a config iff cold_prefill(config) > 1.05 x cold_prefill(baseline)
  (bar = 1.05 x 555.52 = **583.30 t/s**), AND coding score >= baseline score - 1.0
  (**99.0**), AND mean decode TPS >= 0.95 x baseline (**71.9**), AND
  AgentWorld mean >= 0.90 x baseline (**48.2**).
- TIE (cold prefill within ±5% of the bar ratio, i.e. |delta| <= 5%) -> the simpler
  config (fewer changes; baseline = driver defaults, no clock offsets).
- |delta| <= 5% or worse on cold prefill -> KEEP baseline config. No threshold
  changes after the first recomputation's numbers are seen.

Threshold arithmetic (computed from the committed baseline BEFORE any recomputed
verdict exists in the repo):
cold_prefill(baseline, 20261211, n=11 cold samples, Σ2378 tok / Σ4280.7 ms) = 555.52
t/s → **ADOPT bar = 1.05 × 555.52 = 583.30 t/s**. Guardrails: coding ≥ 100.0 − 1.0 =
**99.0**; decode ≥ 0.95 × 75.70 = **71.9 t/s**; AgentWorld ≥ 0.90 × 53.6 = **48.2**
(identical to the committed erxi.2 bars — the baseline decode/score/AW numbers are
unchanged by the metric correction).

Disclosure: during bar derivation one read-only computation touched both result
JSONs, so the OFFSETS recomputation was incidentally visible before this commit. The
rule, its shape, and every bar derive from baseline values only; the decode/coding/AW
bars are byte-identical to the committed erxi.2 pre-registration. Stated here rather
than hidden.

## Sources (committed, read-only)

- Baseline: `docs/benchmarks/20261211_nvdriver_vs_stock/result_qwen38-27b-pi-q4xl-mtp-nb.json`
- OFFSETS arm: `artifacts/result_qwen38-27b-pi-q4xl-mtp-nb.json` in this dir
- AgentWorld: `result_agentworld_qwen38-27b-pi-q4xl-mtp-nb.json` in both dirs
  (metric unchanged; its prompts are effectively never cache-hits and it was never
  the failing gate)

No GPU work: both arms are recomputed from these committed JSONs. No service starts,
no kernel/config changes.

## Verdict

Applied mechanically (corrected metric implemented in `scripts/run_benchmarks.py`
`_coding_perf` and `make_comparison_chart.py` `coding_metrics`, unit-tested, mutation-
checked; both arms recomputed from the committed JSONs through the implemented
function — no GPU work):

gate | bar | OFFSETS | pass
---|---|---:|---
cold coding prefill t/s | > 583.30 | 561.47 | ✗ FAIL (+1.07% vs baseline)
mean decode TPS | ≥ 71.91 | 80.09 | ✓ (+5.8%)
coding score | ≥ 99.0 | 100.0 | ✓
AgentWorld mean | ≥ 48.21 | 49.29 | ✓

Baseline recomputed identically: cold prefill **555.52** t/s (n=11 cold samples,
Σ2378 tok / Σ4280.7 ms), decode 75.70, coding 100.0, AgentWorld 53.57.
OFFSETS: cold prefill **561.47** t/s (n=8 cold samples, Σ1742 tok / Σ3102.6 ms).

**Verdict: KEEP baseline config** — the ADOPT conjunction fails on the cold-prefill
gate (+1.07% < the +5% bar), and |delta| ≤ 5% falls in the pre-registered tie band →
simpler config (driver defaults, no clock offsets). The apparent −24% prefill
"regression" of the erxi.2 verdict is gone: under the honest metric the offsets are a
small positive on prefill, a real +5.8% on decode, and +3.1%/+9.6% on AgentWorld
prefill/decode — but below the pre-registered adoption bar, so they are NOT adopted
on benchmark evidence. erxi.3 does not fire. erxi.1's stability-evidence adoption is
a separate decision that predates this rule and is not changed here (see the
disposition note on gpumod-erxi.3).

## Chart note

`charts/baseline_vs_offsets.png` regenerated with the corrected metric (its Prefill
bar is now COLD prefill: 555.5 → 561.5 t/s, 1.011×; decode 1.058×; AW decode 1.097×).
The erxi.2 REPORT.md and its original chart stay as committed evidence of what the
defective metric produced.
