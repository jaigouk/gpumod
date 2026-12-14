**Verdict: KEEP `qwen38-27b-pi-q4xl-mtp` (Qwen3.8-27B + pi LoRA, thinking off) for the pi.dev coding agent — no Swift arm clears the strict-parity rule (amendment A1); production is unchanged.**

| | pi (I, v1.1.1 twin) | S-x (Swift, xhigh) | S-h (Swift, high) | K (ISTA, xhigh, knowledge arm) |
|---|---:|---:|---:|---:|
| Coding (L1-L5, 5 iterations) | 95.0, 24/25 levels | 95.0, 24/25 levels | **100.0, 25/25 levels** | 98.0, 24/25 levels |
| PASS all coding (min 100, 25/25) | no | no | **yes** | no |
| Context / VRAM free / needles (E2) | 163840 (prod) | 262144 / 3241 MiB / all | 262144 / 3241 MiB / all | 262144 / 3241 MiB / missed 0.1 |
| Time to finished answer, coding (Tc) | **6.63 s** | 12.24 s (×1.85) | 11.01 s (×1.66) | 18.37 s (×2.77) |
| Time to finished answer, AgentWorld (Ta) | 35.95 s | 27.07 s (×0.75) | **17.77 s (×0.49)** | 19.85 s (×0.55) |
| AgentWorld score (n = 14, own `--sampler` protocol) | **52.1** | 41.1 | 42.5 | 33.9 |
| Coding decode t/s (TPS) | 80.1 | 166.2 | 165.5 | 165.5 |

Amendment A1 applied by hand (bars from pi's numbers in `verdict.json`: AW ≥ 52.14 − 5 = **47.14**; Tc ≤ 1.05 × 6.63 = **6.97 s**; Ta ≤ 1.05 × 35.95 = **37.74 s**; ctx ≥ 163840):

| A1 condition | S-x | S-h |
|---|---|---|
| (1) PASS 25/25, min 100 | ✗ 24/25 (L3 it3, 0/3 tests) | ✓ |
| (2) E2: ctx ≥ 163840, free ≥ 1000 MiB, needles 0.1/0.5/0.9 | ✓ | ✓ |
| (3) AW ≥ 47.14 | ✗ 41.1 (−6.1) | ✗ 42.5 (−4.6) |
| (4) Tc ≤ 6.97 s and Ta ≤ 37.74 s | ✗ Tc ×1.85 (Ta ✓) | ✗ Tc ×1.66 (Ta ✓) |
| (5) Integrity (no XID / CONTAMINATION) | ✓ | ✓ |
| **A1 eligible** | **no** | **no** |

Why KEEP pi:

- **S-h is the only arm with a perfect coding run (100.0, 25/25), and it still fails two of the A1 conditions.** Its Tc is 11.01 s = 1.66× pi (the A1 cap is 1.05×), and its AgentWorld score is 42.5, 9.6 points under pi (the A1 allowance is 5). Swift high is faster than pi on AgentWorld (Ta 17.8 s vs 36.0 s) and decodes at about 2× pi's rate, but it spends ~770 reasoning tokens per coding level that pi (thinking off) does not, so its time to a finished coding answer is still 1.66× pi's.
- **S-x (the card's own xhigh setting) fails three:** one genuine L3 miss (0/3 tests), AW 41.1, and Tc 1.85× pi.
- **The pre-registered ru5q mechanics are reported as inputs.** `screen/promotion.json` (rule `screen:25/25+E2+AW>=pi-10`) promotes S-h: its AW 42.5 clears the −10 bar of 42.14 by 0.36 points. `verdict.json` (rule `ru5q:25/25+AW>=pi-10+Tc<=2x+Ta<=2x`) returns **BLOCKED**, because pi failed PASS (24/25) while S-h was ru5q-adoptable (Tc 1.66× ≤ 2×). Under rule §5 BLOCKED calls for one incumbent re-run. It was **not** run, because it cannot change the A1 outcome: E1 keeps the original AW(I), so S-h's AW miss (42.5 < 47.14) stands whatever the re-run scores, and the Tc cap would need pi's Tc to rise from 6.63 s to ≥ 10.49 s (pi measured 6.14–6.63 s across the 20261210, 20261211 and this session).
- **Production is unaffected.** `modes/code.yaml` and the prod preset were not touched; code mode stays pi. Any change to it is the operator's decision, and on these numbers there is nothing to decide.

Descriptive results (no decision power):

- **S-x vs K (weights only, same block, same effort):** coding 95.0 vs 98.0; AgentWorld **41.1 vs 33.9 (+7.1)**; Tc **12.24 s vs 18.37 s (−33%)**; Ta 27.07 s vs 19.85 s (+36%); median coding reasoning tokens **831 vs 1248**.
- **The card's reasoning-efficiency claim:** 1 − median_reasoning(S-x)/median_reasoning(K) = 1 − 831/1248 = **33.4%** fewer reasoning tokens. The card states 48–54%; the smoke effort probe measured 24% (971 vs 1278 mean per level). Swift reasons measurably less than ISTA at the same effort, but by about two-thirds of the claimed amount on this suite.
- **Context:** all three Qwen4 arms ran 262144 ctx with MTP n1 and 3241 MiB VRAM free. S-x and S-h found all needles; probe B's exact-recall rows were 6/6 up to ~241K tokens. K missed the depth-0.1 needle (answer degenerated to "3333…"), which does not matter for a knowledge arm.

Errata / context:

1. **One of the three failed levels is partial credit scored 0** (the grading-script artifact family disclosed in 20261210): K it3 L5 (4/5 tests, 0/10). The other two are genuine: pi it3 L1 (its code did not terminate; execution timeout) and S-x it3 L3 (0/3 tests). Stored results are not re-scored. Re-scoring K's level would not change anything; K is never adoptable.

   > **Erratum (gpumod-07zz, 2026-12-14):** K's miss is not part of an artifact family. `qwen4-35b-gsq-iq3xxs-xhigh-mtp/iter_03/L5` was graded at run time by fence-v2 on its only answer fence (stored grade: rule `first_python`, fence 0 of 1) and passed 4/5 tests: a genuine failure. All three failed levels in this screen are genuine. The 20261210 "artifact family" this item points to was itself corrected (gpumod-ckpk, and gpumod-07zz in that bench's verdict section): two of its three misses were fence-selection errors, the third a real failure. Stored results are not re-scored, and the item above stays as first written. Nothing changes: K is a knowledge arm and is never adoptable.

2. **This is the screen report, not a final run.** 5 iterations per arm (25 levels). Nothing is A1-eligible, so no final round follows.
3. pi scores AW 52.1 here, against 58.9 in 20261210 and 53.6 in the 20261211 nvdriver report, under the same `non_thinking` recipe. At n = 14 the paired standard error is about 6–8 points, so S-h's 9.6-point gap is about 1.2–1.6 SE: directional, not conclusive. A1 is a rule on means and was applied as written.
4. **pi ran 163840 ctx with MTP n2; the Qwen4 arms ran 262144 ctx with MTP n1.** That is the adopted block from the smoke ladder (probe M), the same for all three Qwen4 arms. The A1 speed caps compare time to a finished answer, so each arm's drafting setup is part of what is measured.
5. **The Q8_0 n-gram table is unbenchmarked upstream** (the card used BF16). It is the same file for S-x, S-h and K, so the S-x vs K comparison cancels it.
