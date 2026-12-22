# Verdict: FINAL RUN — cascade3-30b-iq4nl vs mg15-q4xl-low-3x349k (both served in-window)

Verdict: KEEP mg15-q4xl-low-3x349k (mechanical application of PREREG 402d91f2; see the clause lines below)

## Summary

**Verdict: KEEP `mg15-q4xl-low-3x349k` (Muse-Glimmer-1.5-30B UD-Q4_K_XL, effort
low, 3 × 349,696-token slots). The candidate `cascade3-30b-iq4nl` fails the
pre-registered rule on three of five clauses; the fit and retrieval clauses
pass. Cutover is a separate decision; this report does not flip production
(and a KEEP makes it moot for now).**

**Rule (pre-registered in PREREG.md, commit 402d91f2, before artifacts):** ADOPT
Cascade-3 iff F1 `score(C3) ≥ score(MG) − 2.0` AND F2 `≥ 73/75 levels` AND F3
`AW(C3) ≥ AW(MG) − 10` AND F4 fit (ctx ≥ 131072, ≥ 1000 MiB free) AND F5 NIAH
3/3 at 262144 both arms; else KEEP MG.

**Outcome per rule (deciding clause: F2, failed by 36 levels; F1 and F3 also fail):**

| Clause | Required | Measured | Verdict |
|---|---|---|---|
| F1 coding non-inferiority | C3 ≥ 98.0 (100 − 2.0) | **50.33** | ✗ fail |
| F2 levels | ≥ 73/75 | **37/75** | ✗ fail |
| F3 AgentWorld paired | C3 ≥ 42.86 (52.86 − 10) | **22.50** | ✗ fail |
| F4 fit | ctx ≥ 131072, ≥ 1000 MiB free | 262144 served; peak 20090 → **3559 free** | ✓ pass |
| F5 retrieval | NIAH 3/3 @ 262144 both arms | **3/3 both arms** (in-window) | ✓ pass |

Holm across the primary clauses F1 and F3: both fail their margins outright
(by 47.7 and 20.4 points) — no ordering subtlety applies.

Applied mechanically, clause by clause (frozen PREREG thresholds, in-window
measurements only):

- F1 coding NI: 50.33 >= 98.0 -> FAIL (margin -47.67)
- F2 levels: 37/75 >= 73/75 -> FAIL (margin -36)
- F3 AW NI: 22.50 >= 42.86 -> FAIL (margin -20.36)
- F4 fit: ctx 262144 >= 131072 and 3559 >= 1000 -> PASS
- F5 retrieval: 3/3 @ 0.1/0.5/0.9 both arms -> PASS

ADOPT requires ALL; KEEP otherwise -> KEEP.

| Metric | MG low (in-window) | Cascade-3 (in-window) |
|---|---:|---:|
| Coding (L1–L5, 15 iterations) | **100.0**, 75/75 levels | 50.33, 37/75 levels |
| AgentWorld (n = 14, paired) | **52.86** | 22.50 |
| Context / VRAM peak | 1M pool / 23144 MiB | 262144 / 20090 MiB |
| Decode (NIAH answer) | — | ~112 t/s |
| Prefill (NIAH 260k prompt) | — | ~2215 t/s |

## Candidate failure pattern (measured, declared)

Cascade-3's coding collapse is **iteration-shaped, not capability-shaped**:
iterations 1–8 passed **37/40 levels** (L1-L5 scores 5,4,5,5,4,5,5,4 of 5) —
on that stretch it is genuinely competitive. From iteration 9 onward every
level failed with `fence-v2: unfenced` / `SyntaxError in generated code`
(fence_count 0), 15 consecutive zero-scoring iterations: the model stopped
producing parseable fenced code mid-run and did not recover for the rest of
the arm (~9.4 h under sustained generation load).

The PREREG caveats declared before the run: the card's sampler recipe
(`nemotron_cascade`, no penalties, `repetition_penalty 1.0`) was unmeasured
locally, and per the frozen rule **no post-hoc sampler change** (e.g. the
house 1.05 runaway-guard used for Gemma) is permitted without a re-run. This
is exactly the failure class that caveat anticipated; it is recorded as
measured, not patched.

AgentWorld is directionally consistent (22.50 vs 52.86; quality 1.71 vs 2.86,
format 2.36 vs 4.07) but is judged on n=14 — the coding iterations carry the
mechanical decision.

## What the candidate did prove

- **Fit (F4)**: 262144 ctx at the top of the pre-registered ladder on the first
  rung — 20,090 MiB peak, 3,559 MiB free, no ladder descent, no guards, no Xid.
- **Retrieval (F5)**: NIAH 3/3 at 0.1/0.5/0.9 depth on both arms, in-window.
- **Hybrid arch serving**: the muse-1.1.1 build loads and serves the Patriot
  IQ4_NL file with the MoE-cache flags (G1) — the infrastructure works; the
  model's sustained-output stability under the committed recipe does not.

## Operator notes

- Production serving is unchanged and was never flipped (G11).
- The `nemotron_cascade` sampler, preset, and registry entry stay committed as
  bench-arm registrations (harmless to production; port 7155 idle).
- A re-run with a repetition guard (`repetition_penalty 1.05`, the Gemma-class
  runaway precedent) would require a NEW PREREG — thresholds and sampler must
  be re-frozen before numbers are seen again. Not scheduled.

## Errata (2026-12-22, post-close)

- The window was served at :7155; the preset/registry now declare 7153 —
  the SmolSwarm arm (gpumod-38l2.1) landed on 7155 first upstream. Port is
  transport-only (loopback); no measurement is affected.
