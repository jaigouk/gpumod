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

(applied mechanically after the corrected metric is implemented and committed —
section filled in a later commit; no threshold changes after that point either)
