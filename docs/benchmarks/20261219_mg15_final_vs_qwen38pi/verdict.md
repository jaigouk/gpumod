# Verdict: FINAL RUN — mg15-q4xl-low vs qwen38-27b-pi-q4xl-mtp (both served in-window)

## Summary

**Verdict: ADOPT `mg15-q4xl-low` (Muse-Glimmer-1.5-30B UD-Q4_K_XL, effort low,
ctx 131072) — all four pre-registered clauses pass. Cutover is a separate
ticket; this report does not flip production.**

**Rule (pre-registered in PREREG.md, commit 111c0d0, before artifacts):** ADOPT
MG iff F1 `score(MG) ≥ score(pi) − 2.0` AND F2 `≥ 73/75 levels` AND F3
`AW(MG) ≥ AW(pi) − 10` AND F4 fit (ctx ≥ 131072, ≥ 1000 MiB free); else KEEP pi.

**Outcome per rule (deciding clause: F1, passed by 0.33):**

| Clause | Required | Measured | Verdict |
|---|---|---|---|
| F1 coding non-inferiority | MG ≥ 98.0 (100 − 2.0) | **98.33** | ✓ pass (margin 0.33) |
| F2 levels | ≥ 73/75 | **74/75** | ✓ pass |
| F3 AgentWorld paired | MG ≥ 41.79 (51.79 − 10) | **54.64** | ✓ pass (above pi outright) |
| F4 fit | ctx ≥ 131072, ≥ 1000 MiB free | 131072 served; peak 15966 → **8598 free** | ✓ pass |

| Metric | pi twin (in-window) | MG low (in-window) |
|---|---:|---:|
| AgentWorld Ta (s) | **30.71** | 33.50 |
| Coding (L1–L5, 15 iterations) | **100.0**, 75/75 levels | 98.33, 74/75 levels |
| Coding min iteration | 100 | 75 (iter 2) |
| AgentWorld (n = 14, paired) | 51.79 | **54.64** |
| Decode (coding) | **80.5 t/s** | 56.0 t/s |
| Tc coding (s) | **4.11** | 10.56 |
| Context / VRAM peak | 163840 / 22958 MiB | 131072 / 15966 MiB |

MG's single missed level: **iteration 2, L3 "Priority Queue" — "SyntaxError in
generated code"** (fence-v2, a genuine model error, not the gpumod-ckpk
extractor artefact class). pi was a perfect 75/75 this window.

## Research Question

Does MG-low replace pi as the coding-agent model under the paired final-run
gate? **Yes, by the committed rule** — with an honest note: F1 passed by 0.33
points on a 0–100 suite where one L5 is worth 10. pi at 100.0 is the stronger
pure-coding scorer this window; MG's case rests on non-inferiority (F1), fewer
VRAM resources (15.9 vs 22.9 GiB peak → 8.6 GiB free for 1M-context lanes),
and higher paired AgentWorld score (pi stays faster on coding latency: Tc 4.11 vs 10.56 s, Ta 30.7 vs 33.5 s).

## Options Considered

| Option | Pros | Cons |
| ------ | ---- | ---- |
| ADOPT mg15-q4xl-low (chosen) | - Rule satisfied on all four clauses; AW 54.64 > pi 51.79 paired; 8.6 GiB VRAM headroom (1M lanes live, gpumod-ztvm) | - F1 margin 0.33 is inside one grader variance event; Tc still ~2× pi (screen: 10.5 vs 5.4 s) |
| KEEP pi | - Perfect 75/75 this window; fastest coding latency | - Violates the pre-registered rule: F1 98.33 ≥ 98.0 holds, so KEEP would be overriding the frozen rule after seeing numbers — the one thing the framework forbids |

## Recommendation

- **ADOPT-candidate confirmed → file the cutover ticket** (llama-swap member
  promotion / mode change decision, k3s tier note, operator sign-off). The
  cutover ticket owns the production flip and its rollback (pi preset stays
  registered; `gpumod mode switch code` restores).
- Announce the F1 razor margin in the cutover ticket: a single bad iteration on
  the deciding suite is the known risk; the 1M/4×256k concurrency headroom and
  AgentWorld edge are MG's standing advantages.
- Errata: none. No re-scoring; no threshold moved; contamination 0.

## References

- PREREG commit 111c0d0 · result JSONs in this dir · REPORT.md + charts/ ·
  artifacts/isolation_log_final.txt (0 CONTAMINATION, integrity PASS,
  restore verified :7140/:7145) · parent screen 20261219_muse_glimmer15_vs_qwen38pi.

## Follow-up Tasks

- Cutover ticket (filed on close): promote `mg15-q4xl-low` as the coding-agent
  member with an operator-approved rollback plan.
- None for MG itself (all gates met).
