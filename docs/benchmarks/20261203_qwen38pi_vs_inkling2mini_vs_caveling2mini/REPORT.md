# Qwen3.8-pi vs Inkling-2-Mini vs Caveling-2-Mini vs qwen36-27b-mtp-q4 — coding (L1-L5) + AgentWorldBench (RTX 4090 eGPU, Gen1)

## TL;DR

| Model | Coding | σ | Min/Max | 95% CI | TPS | AgentWorld | VRAM idle | GGUF | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| qwen36-27b-mtp-q4-b96k | 96.0 | 8.90 | 75/100 | [91.1, 100.9] | 76.1 | 56.4 | 23073 MB | 16.7 GB | Best AW point estimate; slowest coding answer |
| qwen38-27b-pi-q4xl-mtp | 100.0 | 0.00 | 100/100 | [100.0, 100.0] | 69.7 | 55.4 | 22956 MB | 16.4 GB | **Pick (pi.dev coding agent)**: 100.0, fastest answer |
| inkling2-mini-q4xl-dspark | 98.3 | 6.45 | 75/100 | [94.8, 101.9] | 71.3 | 44.3 | 22584 MB | 16.4 GB | Lowest AW; 2 truncated |
| caveling2-mini-nvfp4-dspark | 98.3 | 6.45 | 75/100 | [94.8, 101.9] | 68.4 | 49.6 | 22780 MB | 17.0 GB | Cheapest thinking arm; low draft accept |
| inkling2-mini-nvfp4-dspark | 100.0 | 0.00 | 100/100 | [100.0, 100.0] | 69.4 | 48.6 | 22295 MB | 16.4 GB | 100.0 coding; slow on AW |

## Verdict

**Pick for the pi.dev coding agent: `qwen38-27b-pi-q4xl-mtp` (Qwen3.8-27B + pi LoRA, thinking off).**

| | pi | Best thinking arm |
|---|---:|---:|
| Coding (L1-L5, 15 iterations) | **100.0**, every level 15/15 | 100.0 (Inkling NVFP4) |
| Time to finished answer, coding | **6.4 s** | 21.6 s (Caveling) |
| Time to finished answer, AgentWorld | **39.8 s** | 60.9 s (qwen36 twin) |
| AgentWorld score (n = 14) | 55.4 | 56.4 (qwen36 twin, 95% CI [38.7, 74.2]) |
| Decode | 69.7 t/s | 76.1 t/s (qwen36 twin) |
| Adopted context / VRAM peak | 163840 / 22966 MiB | — |

Why pi:

- **It is the only arm that is both perfect and fast on coding.** It passes all 75 coding levels and answers in 6.4 s on average, about 3.4× faster than the fastest thinking arm. In an agent loop, that time saving repeats on every turn.
- **It gives up nothing measurable on world-modeling.** Its AgentWorld score of 55.4 is 1.0 below the best arm, well inside that arm's 95% CI, and it gets there in 39.8 s per sample against 60.9 s.
- **It spends no tokens on reasoning.** Thinking is off, so the mean output is 342 tokens per coding level against 1,402–7,505 for the thinking arms. That keeps the agent's context free for code and tool output.
- **It fits the card with a 160K context** (q4_0 KV, MTP n2, 89.2% draft acceptance on coding).

The other arms:

- **qwen36-27b-mtp-q4 (incumbent twin):** best AgentWorld point estimate and fastest decode, but it scores 96.0 on coding and needs 104.0 s per coding answer.
- **Caveling-2-Mini NVFP4:** the cheapest thinking arm (21.6 s, 98.3 coding), but it has the lowest draft acceptance (40.4%), and its context is capped at 98K because decode drops at 256K.
- **Inkling-2-Mini (Q4_K_XL and NVFP4):** 98.3–100.0 coding, but the slowest on AgentWorld (109.2–158.1 s) and the lowest AgentWorld scores (44.3–48.6).

Limits of this verdict: L1-L5 is saturated (every arm scores 96–100), and AgentWorld with n = 14 is directional only. The pick rests on time to a correct answer, not on a quality gap. pi is a thinking-off arm, so the comparison is "fast correct answer without reasoning" against "reasoning models". It is not a like-for-like ranking. Next challenger: Qwen4-35B-A3B (2026-12-04 screen), benchmarked against pi on the same build.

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
| llama.cpp | v1.1.0 (~/bin/llama.cpp-v1.1.0, tag v1.1.0 = b12774, commit 1715275) |

## Models tested

| Model | Source | Architecture | Quant | GGUF | Sampler | Port |
|---|---|---|---|---:|---|---:|
| `qwen36-27b-mtp-q4-b96k` | `unsloth/Qwen3.6-27B-MTP-GGUF` | dense-27B+mtp | UD-Q4_K_XL | 16.7 GB | THINKING_CODING | 7125 |
| `qwen38-27b-pi-q4xl-mtp` | `unsloth/Qwen3.8-27B-GGUF` | dense-27B+mtp+lora | UD-Q4_K_XL | 16.4 GB | temp=0.7/top_k=20 | 7121 |
| `inkling2-mini-q4xl-dspark` | `unsloth/Inkling-2-Mini-GGUF` | looped-moe-26B-A3.4B+dspark | UD-Q4_K_XL | 16.4 GB | temp=1.0/top_k=0 | 7122 |
| `caveling2-mini-nvfp4-dspark` | `caveman-so/caveling-2-mini-GGUF` | looped-moe-26B-A3.4B+dspark | NVFP4 | 17.0 GB | temp=1.0/top_k=0 | 7123 |
| `inkling2-mini-nvfp4-dspark` | `ggml-org/Inkling-2-Mini-GGUF` | looped-moe-26B-A3.4B+dspark | NVFP4 | 16.4 GB | temp=1.0/top_k=0 | 7124 |

## Performance

Prefill = Σprompt tokens / Σprefill time; draft accept = Σaccepted / Σdrafted; max ctx = max(cached + prompt + generated) per coding level. AW throughputs are token-weighted (Σtokens / Σms) from raw server timings; older AgentWorld results without them fall back to the mean of per-request rates. Reasoning tokens are approximate on llama-server (re-tokenized text). — = not reported (legacy run or no drafter).

| Model | Prefill t/s | Draft accept | Median answer (s) | Max ctx | Median reasoning tok | AW prefill t/s | AW decode t/s | AW draft accept | AW median reasoning tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen36-27b-mtp-q4-b96k | 464.7 | 79.8% | 68.9 | 32978 | 5058 | 1431.3 | 67.4 | 88.5% | 1070 |
| qwen38-27b-pi-q4xl-mtp | 27.3 | 89.2% | 5.1 | 1423 | — | 1330.4 | 59.8 | 98.4% | — |
| inkling2-mini-q4xl-dspark | 501.9 | 63.1% | 35.3 | 8400 | 1967 | 396.0 | 68.0 | 88.9% | 640 |
| caveling2-mini-nvfp4-dspark | 674.6 | 40.4% | 21.6 | 3227 | 966 | 594.4 | 65.3 | 55.6% | 534 |
| inkling2-mini-nvfp4-dspark | 692.7 | 60.8% | 39.9 | 12014 | 2214 | 584.9 | 63.4 | 74.7% | 734 |

## Coding suite (L1-L5)

Per-level pass counts (of N iterations) and mean score.

| Model | L1 | L2 | L3 | L4 | L5 | Score |
|---|---:|---:|---:|---:|---:|---:|
| qwen36-27b-mtp-q4-b96k | 14/15 | 15/15 | 15/15 | 14/15 | 13/15 | 96.0 |
| qwen38-27b-pi-q4xl-mtp | 15/15 | 15/15 | 15/15 | 15/15 | 15/15 | 100.0 |
| inkling2-mini-q4xl-dspark | 15/15 | 14/15 | 15/15 | 15/15 | 15/15 | 98.3 |
| caveling2-mini-nvfp4-dspark | 15/15 | 14/15 | 15/15 | 15/15 | 15/15 | 98.3 |
| inkling2-mini-nvfp4-dspark | 15/15 | 15/15 | 15/15 | 15/15 | 15/15 | 100.0 |

## AgentWorldBench (world-modeling)

Five-dimensional reference-grounded judge, 0-100 per domain.

| Model | MCP | SEARCH | TERMINAL | SWE | ANDROID | WEB | OS | Overall | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen36-27b-mtp-q4-b96k | 52.5 | 32.5 | 67.5 | 60.0 | 70.0 | 30.0 | 82.5 | 56.4 | 14/14 |
| qwen38-27b-pi-q4xl-mtp | 32.5 | 10.0 | 50.0 | 100.0 | 75.0 | 25.0 | 95.0 | 55.4 | 14/14 |
| inkling2-mini-q4xl-dspark | 52.5 | 37.5 | 15.0 | 60.0 | 75.0 | 25.0 | 45.0 | 44.3 | 14/14 |
| caveling2-mini-nvfp4-dspark | 52.5 | 32.5 | 40.0 | 57.5 | 57.5 | 30.0 | 77.5 | 49.6 | 14/14 |
| inkling2-mini-nvfp4-dspark | 52.5 | 30.0 | 25.0 | 60.0 | 60.0 | 25.0 | 87.5 | 48.6 | 14/14 |

### Judge dimensions (mean 1-5)

| Model | Format | Factuality | Consistency | Realism | Quality | Judge |
|---|---:|---:|---:|---:|---:|---|
| qwen36-27b-mtp-q4-b96k | 4.00 | 2.43 | 3.36 | 3.43 | 3.07 | opus |
| qwen38-27b-pi-q4xl-mtp | 3.86 | 2.57 | 3.21 | 3.50 | 2.93 | opus |
| inkling2-mini-q4xl-dspark | 3.36 | 2.21 | 2.86 | 2.93 | 2.50 | opus |
| caveling2-mini-nvfp4-dspark | 4.00 | 2.14 | 2.93 | 3.29 | 2.57 | opus |
| inkling2-mini-nvfp4-dspark | 3.57 | 2.36 | 3.07 | 3.07 | 2.64 | opus |

## Methodology caveats

- qwen38-27b-pi-q4xl-mtp runs with thinking OFF: a separate class, compared on time-to-finished-answer, not ranked against the thinking arms.
- Prefill is not head-to-head: the Inkling family runs a smaller micro-batch than the Qwen arms (a compute-buffer limit found in earlier context tuning).
- Context and KV cache type differ per arm (adopted during earlier context tuning); see README.md for the per-arm table.
- Inkling-family reasoning_effort = template default 0.9 (high). AgentWorld --gen-temp 0.6 for every arm (not Inkling's recommended 1.0).
- AgentWorld --gen-max-tokens 32768 (raised from the older 2048 cap): NOT comparable with older bench dirs run at 2048. reasoning_tokens on llama-server is a re-tokenization of reasoning_content (approximate).
- Coding scores re-scored from saved responses after a code-extraction fix in the grader; generations unchanged. The 95% CI is mean ± t·s/√n over the 15 iteration scores and is not clipped at the 100-point maximum, so an upper bound can exceed 100 (e.g. 101.9).
