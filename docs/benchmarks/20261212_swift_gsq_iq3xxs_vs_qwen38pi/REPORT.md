# Swift Qwen4-35B-A3B GSQ-RCO IQ3_XXS screen (xhigh + high, ISTA xhigh knowledge arm) vs qwen38-27b-pi-q4xl-mtp: coding (L1-L5, 5 iters) + AgentWorldBench (RTX 4090 eGPU, Gen1)

## TL;DR

| Model | Coding | σ | Min/Max | 95% CI | TPS | AgentWorld | VRAM idle | GGUF | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| qwen38-27b-pi-q4xl-mtp-nb | 95.0 | 11.18 | 75/100 | [81.1, 108.9] | 80.1 | 52.1 | 22942 MB | 16.4 GB | BASELINE · KEEP (24/25; A1 decides) |
| swift-qwen4-35b-gsq-iq3xxs-xhigh | 95.0 | 11.18 | 75/100 | [81.1, 108.9] | 166.2 | 41.1 | 20380 MB | 14.5 GB | FAIL A1 · 24/25 · AW −11.1 · Tc ×1.85 |
| swift-qwen4-35b-gsq-iq3xxs | 100.0 | 0.00 | 100/100 | [100.0, 100.0] | 165.5 | 42.5 | 20380 MB | 14.5 GB | FAIL A1 · 25/25 ✓ · AW −9.6 · Tc ×1.66 |
| qwen4-35b-gsq-iq3xxs-xhigh-mtp | 98.0 | 4.47 | 90/100 | [92.4, 103.6] | 165.5 | 33.9 | 20380 MB | 14.5 GB | KNOWLEDGE ARM · 24/25 · AW −18.2 |

**Raw speed is not the problem.** On the adopted block (262144 ctx, MTP n1), the Qwen4 GSQ-RCO arms decode at about 165 t/s, roughly 2× pi's 80 t/s, and Swift high finishes AgentWorld answers in half pi's time (Ta 17.8 s vs 36.0 s). On coding the order reverses: thinking costs Swift high about 770 reasoning tokens per level, which pi (thinking off) never spends, so its time to a finished coding answer is 1.66× pi's (11.0 s vs 6.6 s). The speed gap is a reasoning-token gap, not a decode gap. A Qwen4 arm with thinking off is the one setting that could close it, and it has not been measured.

**AgentWorld differs by domain.** Each domain cell is only 2 tasks, so one cell moves 25–50 points on a single task. Read across this bench, the two earlier Qwen4 screens (20261205, 20261210) and the 20261208 pi screen (10 Qwen4 arms, 4 pi runs), only two domain patterns repeat. Qwen4 is consistently stronger on **OS** (92.5–95 in most arms vs pi's 70–85), and pi is consistently stronger on **TERMINAL** (42.5–65 vs 7.5–35), which is the core of coding-agent work. SWE and SEARCH swing from 0 to 100 between runs and carry no signal at n = 2. Of the Qwen4 arms, Swift high has the best mix: the highest AgentWorld of this screen (42.5), the best OS, ANDROID and TERMINAL of the three Qwen4 arms, a 25/25 coding run, and all needles at 262144 ctx. It is a candidate for OS, web and long-context agent work next to pi, not a replacement for pi in code mode. High effort also beat xhigh on AgentWorld wherever both were run (ISTA 46.4 vs 38.2 in 20261210, Swift 42.5 vs 41.1 here).

## Verdict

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

## Charts

![Overall: coding vs world-modeling](charts/overall.png)

*Overall: coding vs world-modeling*

![AgentWorldBench per-domain (0-100)](charts/agentworld_domains.png)

*AgentWorldBench per-domain (0-100)*

![AgentWorldBench judge dimensions (1-5)](charts/agentworld_dimensions.png)

*AgentWorldBench judge dimensions (1-5)*

![Coding suite per-level pass rate](charts/coding_levels.png)

*Coding suite per-level pass rate*

![Generation throughput (TPS)](charts/tps.png)

*Generation throughput (TPS)*

## Setup

| Component | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 4090, 24564 MiB |
| NVIDIA driver | 580.196.07 userspace + nvidia_rs.ko 0.2.0 (6 nvidia_rs modules loaded; nvdriver, for the whole run window) |
| Host RAM | 29 GiB |
| Stability defaults | GGML_CUDA_NO_PINNED=1 (template default); preflight RAM/VRAM checks |
| llama.cpp | v1.1.1 (~/bin/llama.cpp-v1.1.1, commit 1579b02, includes PR #33626) |

## Models tested

| Model | Source | Architecture | Quant | GGUF | Sampler | Port |
|---|---|---|---|---:|---|---:|
| `qwen38-27b-pi-q4xl-mtp-nb` | `unsloth/Qwen3.8-27B-GGUF` | dense-27B+mtp+lora | UD-Q4_K_XL | 16.4 GB | NON_THINKING | 7128 |
| `swift-qwen4-35b-gsq-iq3xxs-xhigh` | `ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF` | moe-35B-A3B+engram-ngram | IQ3_XXS + ngram Q8_0 | 14.5 GB | QWEN4_THINKING | 7141 |
| `swift-qwen4-35b-gsq-iq3xxs` | `ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF` | moe-35B-A3B+engram-ngram | IQ3_XXS + ngram Q8_0 | 14.5 GB | QWEN4_THINKING | 7142 |
| `qwen4-35b-gsq-iq3xxs-xhigh-mtp` | `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` | moe-35B-A3B+engram-ngram | IQ3_XXS + ngram Q8_0 | 14.5 GB | QWEN4_THINKING | 7144 |

## Performance

Prefill = Σprompt tokens / Σprefill time; draft accept = Σaccepted / Σdrafted; max ctx = max(cached + prompt + generated) per coding level. AW throughputs are token-weighted (Σtokens / Σms) from raw server timings; older AgentWorld results without them fall back to the mean of per-request rates. Reasoning tokens are approximate on llama-server (re-tokenized text). — = not reported (legacy run or no drafter).

| Model | Prefill t/s | Draft accept | Median answer (s) | Max ctx | Median reasoning tok | AW prefill t/s | AW decode t/s | AW draft accept | AW median reasoning tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen38-27b-pi-q4xl-mtp-nb | 557.8 | 87.8% | 4.2 | 1038 | — | 1499.4 | 67.8 | 93.9% | — |
| swift-qwen4-35b-gsq-iq3xxs-xhigh | — | 84.1% | 10.3 | 3705 | 831 | 3630.9 | 136.5 | 85.5% | 176 |
| swift-qwen4-35b-gsq-iq3xxs | — | 83.6% | 9.5 | 3317 | 769 | 3640.3 | 148.2 | 94.2% | 180 |
| qwen4-35b-gsq-iq3xxs-xhigh-mtp | — | 84.3% | 15.5 | 7231 | 1248 | 3640.2 | 144.5 | 95.3% | 209 |

## Coding suite (L1-L5)

Per-level pass counts (of N iterations) and mean score.

| Model | L1 | L2 | L3 | L4 | L5 | Score |
|---|---:|---:|---:|---:|---:|---:|
| qwen38-27b-pi-q4xl-mtp-nb | 4/5 | 5/5 | 5/5 | 5/5 | 5/5 | 95.0 |
| swift-qwen4-35b-gsq-iq3xxs-xhigh | 5/5 | 5/5 | 4/5 | 5/5 | 5/5 | 95.0 |
| swift-qwen4-35b-gsq-iq3xxs | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 100.0 |
| qwen4-35b-gsq-iq3xxs-xhigh-mtp | 5/5 | 5/5 | 5/5 | 5/5 | 4/5 | 98.0 |

## AgentWorldBench (world-modeling)

Five-dimensional reference-grounded judge, 0-100 per domain.

| Model | MCP | SEARCH | TERMINAL | SWE | ANDROID | WEB | OS | Overall | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen38-27b-pi-q4xl-mtp-nb | 42.5 | 27.5 | 65.0 | 52.5 | 80.0 | 27.5 | 70.0 | 52.1 | 14/14 |
| swift-qwen4-35b-gsq-iq3xxs-xhigh | 27.5 | 17.5 | 22.5 | 52.5 | 67.5 | 20.0 | 80.0 | 41.1 | 14/14 |
| swift-qwen4-35b-gsq-iq3xxs | 35.0 | 10.0 | 32.5 | 20.0 | 75.0 | 32.5 | 92.5 | 42.5 | 14/14 |
| qwen4-35b-gsq-iq3xxs-xhigh-mtp | 45.0 | 15.0 | 25.0 | 0.0 | 55.0 | 27.5 | 70.0 | 33.9 | 14/14 |

### Judge dimensions (mean 1-5)

| Model | Format | Factuality | Consistency | Realism | Quality | Judge |
|---|---:|---:|---:|---:|---:|---|
| qwen38-27b-pi-q4xl-mtp-nb | 3.71 | 2.43 | 3.14 | 3.36 | 2.79 | opus |
| swift-qwen4-35b-gsq-iq3xxs-xhigh | 3.07 | 2.14 | 2.86 | 2.71 | 2.43 | opus |
| swift-qwen4-35b-gsq-iq3xxs | 3.21 | 2.07 | 2.93 | 2.86 | 2.43 | opus |
| qwen4-35b-gsq-iq3xxs-xhigh-mtp | 3.21 | 1.57 | 2.21 | 2.71 | 2.07 | opus |

## Methodology caveats

- SCREEN, not the final run: 5 coding iterations per arm (25 levels). Deciding rule = README amendment A1 (strict parity: ctx >= 163840, 25/25, AW >= AW(pi) - 5, Tc and Ta <= 1.05x pi). promotion.json (screen:25/25+E2+AW>=pi-10) and verdict.json (ru5q:25/25+AW>=pi-10+Tc<=2x+Ta<=2x) are computed as inputs and reported. The 20261210 verdict.json used q545+E1+E2; the screen rule is unchanged.
- K = qwen4-35b-gsq-iq3xxs-xhigh-mtp is a PRE-REGISTERED KNOWLEDGE ARM (ISTA weights on the Swift arms' block): measured, never adoptable. S-x vs K is the weights-only comparison.
- All arms on llama.cpp v1.1.1. The pi arm is qwen38-27b-pi-q4xl-mtp-nb, a twin of the production pick (163840 q4_0 K/V, MTP n2, thinking OFF). Qwen4 arms: 262144 q8_0 K/V + MTP n1 (q8_0 draft KV), --ple ngram Q8_0 (lazy CPU mmap), thinking ON.
- AgentWorld runs the deciding protocol only: each arm's own sampler recipe via --sampler (pi-nb non_thinking; Qwen4 arms qwen4_thinking = the card defaults). --gen-max-tokens 32768. n = 14 is directional (paired SE about 6-8 points in 20261210).
- Isolation: prod blocked, mode blank, eGPU integrity gate, per-arm watchdog for foreign compute PIDs and kernel Xid lines (nvidia_rs, gpumod-fibk). One untimed warm-up request per arm runs before iteration 1.
