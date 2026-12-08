# pi-adapted options screen (training sampling, xhigh thinking, Q5_K_XL base under the LoRA) vs the incumbent pi stack: coding (L1-L5, 5 iters) + AgentWorldBench (RTX 4090 eGPU, Gen1)

## TL;DR

| Model | Coding | σ | Min/Max | 95% CI | TPS | AgentWorld | VRAM idle | GGUF | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| qwen38-27b-pi-q4xl-mtp-nb | 100.0 | 0.00 | 100/100 | [100.0, 100.0] | 69.3 | 53.2 | 22958 MB | 16.4 GB | BASELINE · KEEP |
| qwen38-27b-pi-q4xl-mtp-sampler08 | 100.0 | 0.00 | 100/100 | [100.0, 100.0] | 65.6 | 49.6 | 22958 MB | 16.4 GB | 25/25 ✓ · AW bar ✓ · loses rank to q5xl |
| qwen38-27b-pi-q4xl-mtp-xhigh | 100.0 | 0.00 | 100/100 | [100.0, 100.0] | 54.9 | 40.4 | 22964 MB | 16.4 GB | KNOWLEDGE arm · AW −12.8 · never adoptable |
| qwen38-27b-pi-q4xl-mtp-q5xl | 100.0 | 0.00 | 100/100 | [100.0, 100.0] | 33.3 | 60.0 | 23051 MB | 19.5 GB | ADOPT · AW +6.8 · ×1.69 Tc ≤ 2× |

## Verdict

**Verdict: ADOPT `qwen38-27b-pi-q4xl-mtp-q5xl` (UD-Q5_K_XL base under the pi LoRA, MTP-less at 147456) — recomputed by `python -m gpumod.benchmarks.verdict` under the pre-registered rule `ru5q:25/25+AW>=pi-10+Tc<=2x+Ta<=2x`, no hand-flipped verdict.**

| | pi (v1.1.1 twin, incumbent) | S1 (sampler08) | S2 (xhigh, knowledge) | S3 (q5xl, ADOPTED) |
|---|---:|---:|---:|---:|
| Coding (L1-L5, 5 iterations) | 100.0, 25/25 | 100.0, 25/25 | 100.0, 25/25 | **100.0, 25/25** |
| PASS all coding (min 100, 25/25) | yes | yes | yes | **yes** |
| Time to finished answer, coding (Tc) | **6.49 s** | 6.98 s (×1.08) | 218.1 s (×33.6) | 10.99 s (×1.69) |
| Time to finished answer, AgentWorld (Ta) | 40.0 s | **36.6 s** | 128.5 s | 54.7 s (×1.37) |
| AgentWorld score (n = 14, own `--sampler` protocol) | 53.2 | 49.6 | 40.4 | **60.0** |
| Adoptable under the rule | incumbent | yes | no (knowledge arm) | **yes (winner)** |

Why ADOPT q5xl:

- **S3 is the only arm that raises quality:** AgentWorld 60.0 (+6.8 over pi) with 25/25 coding — the adapter card's "the closer the base is to the BF16 it trained on, the closer you get to the trained behavior" holds at Q5_K_XL on our workload. It stays inside the pre-registered speed caps (Tc ×1.69 ≤ 2×, Ta ×1.37 ≤ 2×), so the rule's winner is unambiguous. `sampler08` also qualified (AW 49.6 ≥ the 43.2 bar, ×1.08 / ×0.91 speed) but loses the pre-registered rank (levels, coding mean, AgentWorld mean, −Tc) on the AgentWorld axis, 49.6 < 60.0.
- **S2 (xhigh) answers the knowledge question: thinking on does NOT help the pi stack.** AW 40.4 (−12.8 vs pi, far outside the −10 bar and the n=14 noise band of ~6-8 points), coding Tc ×33.6 — the ~10.3K reasoning tokens per level bought nothing on our workload. This matches the adapter card's own quality-neutral-at-×4-tokens finding, with the multiplier measured here at ×34 for zero gain. It was pre-registered as never adoptable; its row is a disclosure.
- **S1 (the card's training sampling, temp 0.8 / top-p 1.0 / top-k off) is a wash:** coding 100.0 at ×1.08 Tc but AgentWorld −3.6, and it loses the rank to S3. The production NON_THINKING recipe (temp 0.7 / top-p 0.8) stays.
- **S4 (UD-Q6_K_XL) never ran: rejected at the smoke** — the weights alone (23.56 GiB) leave ~0.4 GiB of the card, so every ctx ≥ 131072 fails the KV allocation with or without MTP. Q8_0-class fidelity remains out of scope on this 24 GB host (both the base and the merged Q8_0 are ~28.6 GB).
- **S3 runs MTP-less while pi keeps MTP n2.** The Q5_K_XL base is 3.2 GB heavier and the MTP context did not fit at any eligible ctx (512 MiB short at 131072, also with `--ubatch-size 256`); the adopted ctx is the climb's 147456 (163840 left 660 MiB, under the 1000 floor). The ×1.69 coding-Tc cap absorbs the decode gap by design (33 vs 69 TPS token-weighted).

Caveats:

1. **Screen, not the final run**: 5 coding iterations per arm (25 levels). The rule was applied as pre-registered on these numbers; the production preset change lands in a separate follow-up commit and needs a fresh preflight pass.
2. At n = 14 the AgentWorld paired difference against pi has a standard error of roughly 6-8 points; S3's +6.8 is inside that band, and the adoption rides the pre-registered rule (allowance 10), not a significance claim.
3. All four arms ran on llama.cpp v1.1.1 on the same host window with 0 CONTAMINATION lines in `isolation.log`; eGPU integrity PASS, prod blocked, mode blank, per-arm watchdog clean.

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
| NVIDIA driver | 580.159.03 (open kernel modules; loaded for the whole run window) |
| Host RAM | 29 GiB |
| Stability defaults | GGML_CUDA_NO_PINNED=1 (template default); preflight RAM/VRAM checks |
| llama.cpp | v1.1.1 (~/bin/llama.cpp-v1.1.1, commit 1579b02, includes PR #33626) |

## Models tested

| Model | Source | Architecture | Quant | GGUF | Sampler | Port |
|---|---|---|---|---:|---|---:|
| `qwen38-27b-pi-q4xl-mtp-nb` | `unsloth/Qwen3.8-27B-GGUF` | dense-27B+mtp+lora | UD-Q4_K_XL | 16.4 GB | NON_THINKING | 7128 |
| `qwen38-27b-pi-q4xl-mtp-sampler08` | `unsloth/Qwen3.8-27B-GGUF` | dense-27B+mtp+lora | UD-Q4_K_XL | 16.4 GB | PI_TRAINING | 7137 |
| `qwen38-27b-pi-q4xl-mtp-xhigh` | `unsloth/Qwen3.8-27B-GGUF` | dense-27B+mtp+lora | UD-Q4_K_XL | 16.4 GB | NON_THINKING | 7138 |
| `qwen38-27b-pi-q4xl-mtp-q5xl` | `unsloth/Qwen3.8-27B-GGUF` | dense-27B+mtp+lora | UD-Q5_K_XL | 19.5 GB | NON_THINKING | 7139 |

## Performance

Prefill = Σprompt tokens / Σprefill time; draft accept = Σaccepted / Σdrafted; max ctx = max(cached + prompt + generated) per coding level. AW throughputs are token-weighted (Σtokens / Σms) from raw server timings; older AgentWorld results without them fall back to the mean of per-request rates. Reasoning tokens are approximate on llama-server (re-tokenized text). — = not reported (legacy run or no drafter).

| Model | Prefill t/s | Draft accept | Median answer (s) | Max ctx | Median reasoning tok | AW prefill t/s | AW decode t/s | AW draft accept | AW median reasoning tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen38-27b-pi-q4xl-mtp-nb | 75.5 | 89.1% | 5.4 | 849 | — | 1317.3 | 58.5 | 96.3% | — |
| qwen38-27b-pi-q4xl-mtp-sampler08 | 76.0 | 87.7% | 5.3 | 1112 | — | 1319.2 | 56.0 | 97.7% | — |
| qwen38-27b-pi-q4xl-mtp-xhigh | 174.9 | 61.5% | 224.1 | 25787 | 11759 | 1317.8 | 51.8 | 74.6% | 1634 |
| qwen38-27b-pi-q4xl-mtp-q5xl | 67.7 | — | 9.8 | 849 | — | 1597.6 | 30.3 | — | — |

## Coding suite (L1-L5)

Per-level pass counts (of N iterations) and mean score.

| Model | L1 | L2 | L3 | L4 | L5 | Score |
|---|---:|---:|---:|---:|---:|---:|
| qwen38-27b-pi-q4xl-mtp-nb | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 100.0 |
| qwen38-27b-pi-q4xl-mtp-sampler08 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 100.0 |
| qwen38-27b-pi-q4xl-mtp-xhigh | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 100.0 |
| qwen38-27b-pi-q4xl-mtp-q5xl | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 100.0 |

## AgentWorldBench (world-modeling)

Five-dimensional reference-grounded judge, 0-100 per domain.

| Model | MCP | SEARCH | TERMINAL | SWE | ANDROID | WEB | OS | Overall | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen38-27b-pi-q4xl-mtp-nb | 40.0 | 30.0 | 62.5 | 52.5 | 82.5 | 25.0 | 80.0 | 53.2 | 14/14 |
| qwen38-27b-pi-q4xl-mtp-sampler08 | 37.5 | 15.0 | 45.0 | 55.0 | 80.0 | 30.0 | 85.0 | 49.6 | 14/14 |
| qwen38-27b-pi-q4xl-mtp-xhigh | 47.5 | 30.0 | 27.5 | 7.5 | 52.5 | 35.0 | 82.5 | 40.4 | 14/14 |
| qwen38-27b-pi-q4xl-mtp-q5xl | 52.5 | 32.5 | 42.5 | 100.0 | 80.0 | 30.0 | 82.5 | 60.0 | 14/14 |

### Judge dimensions (mean 1-5)

| Model | Format | Factuality | Consistency | Realism | Quality | Judge |
|---|---:|---:|---:|---:|---:|---|
| qwen38-27b-pi-q4xl-mtp-nb | 3.64 | 2.50 | 3.29 | 3.43 | 2.79 | opus |
| qwen38-27b-pi-q4xl-mtp-sampler08 | 3.64 | 2.21 | 3.07 | 3.36 | 2.64 | opus |
| qwen38-27b-pi-q4xl-mtp-xhigh | 3.29 | 1.86 | 2.79 | 2.86 | 2.29 | opus |
| qwen38-27b-pi-q4xl-mtp-q5xl | 4.14 | 2.64 | 3.43 | 3.64 | 3.14 | opus |

## Methodology caveats

- SCREEN, not the final run: 5 coding iterations per arm (25 levels). Decision rule (pre-registered before the run, gpumod-ru5q): an arm is adoptable only if it passes all 25 levels AND AgentWorld >= AW(pi) - 10 AND Tc <= 2x pi's Tc AND Ta <= 2x pi's Ta (quality-first, no speed sacrifice). S2 pi-xhigh is a pre-registered KNOWLEDGE arm: it cannot be adopted regardless of its numbers.
- All arms on llama.cpp v1.1.1. The pi arm is qwen38-27b-pi-q4xl-mtp-nb, a twin of the production pick that differs only in build/port/alias; thinking OFF.
- AgentWorld runs the deciding protocol only: each arm's own sampler recipe via --sampler (pi-nb, pi-xhigh, pi-q5xl non_thinking; pi-sampler08 pi_training = the adapter card's training sampling temp 0.8 / top-p 1.0 / top-k off). --gen-max-tokens 32768.
- Context and KV come from the presets: pi arms run MTP n2 at 163840 q4_0 K/V + q8_0 MTP KV (the prod preset block, qwen38-27b-pi-q4xl-mtp-nb.yaml); pi-q5xl runs MTP-less at 147456 q4_0 K/V (its climb-adopted ctx, qwen38-27b-pi-q4xl-mtp-q5xl.yaml) — the MTP context did not fit on the Q5_K_XL base.
- The pi-xhigh arm sets reasoning_effort xhigh server-side (thinking on, its preset's --chat-template-kwargs); it was pre-registered as a knowledge arm and its rows read as an answer to 'does xhigh help the pi stack at all on our workload?', not as a candidate. One untimed warm-up request per arm runs before iteration 1; major faults are logged per arm in isolation.log.
