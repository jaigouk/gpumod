# Qwen3.8-pi vs Inkling-2-Mini vs Caveling-2-Mini vs qwen36-27b-mtp-q4 — coding (L1-L5) + AgentWorldBench (RTX 4090 eGPU, Gen1)

> **Coding scores pending re-score.** A scoring bug (gpumod-hs69.33) graded the Inkling-family
> arms' unfenced final code together with their reasoning. Their coding scores below are too low;
> qwen36 and pi are unaffected, and AgentWorld is unaffected. This file is regenerated in place
> once the re-score (gpumod-hs69.34) lands.

## TL;DR

| Model | Coding | σ | Min/Max | 95% CI | TPS | AgentWorld | VRAM idle | GGUF | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| qwen36-27b-mtp-q4-b96k | 96.0 | 8.90 | 75/100 | [91.1, 100.9] | 76.1 | 56.4 | 23073 MB | — | — |
| qwen38-27b-pi-q4xl-mtp | 100.0 | 0.00 | 100/100 | [100.0, 100.0] | 69.7 | 55.4 | 22956 MB | — | — |
| inkling2-mini-q4xl-dspark | 73.7 | 25.25 | 15/100 | [59.7, 87.6] | 71.3 | 44.3 | 22584 MB | — | — |
| caveling2-mini-nvfp4-dspark | 41.7 | 24.03 | 15/90 | [28.4, 54.9] | 68.4 | 49.6 | 22780 MB | — | — |
| inkling2-mini-nvfp4-dspark | 57.3 | 24.04 | 15/90 | [44.0, 70.6] | 69.4 | 48.6 | 22295 MB | — | — |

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
| Host RAM | 29 GiB |
| Stability defaults | GGML_CUDA_NO_PINNED=1 (template default); preflight RAM/VRAM checks |

## Models tested

| Model | Source | Architecture | Quant | GGUF | Sampler | Port |
|---|---|---|---|---:|---|---:|
| `qwen36-27b-mtp-q4-b96k` | `unsloth/Qwen3.6-27B-MTP-GGUF` | dense-27B+mtp | UD-Q4_K_XL | — | THINKING_CODING | 7125 |
| `qwen38-27b-pi-q4xl-mtp` | `unsloth/Qwen3.8-27B-GGUF` | dense-27B+mtp+lora | UD-Q4_K_XL | — | temp=0.7/top_k=20 | 7121 |
| `inkling2-mini-q4xl-dspark` | `unsloth/Inkling-2-Mini-GGUF` | looped-moe-26B-A3.4B+dspark | UD-Q4_K_XL | — | temp=1.0/top_k=0 | 7122 |
| `caveling2-mini-nvfp4-dspark` | `caveman-so/caveling-2-mini-GGUF` | looped-moe-26B-A3.4B+dspark | NVFP4 | — | temp=1.0/top_k=0 | 7123 |
| `inkling2-mini-nvfp4-dspark` | `ggml-org/Inkling-2-Mini-GGUF` | looped-moe-26B-A3.4B+dspark | NVFP4 | — | temp=1.0/top_k=0 | 7124 |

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
| inkling2-mini-q4xl-dspark | 13/15 | 9/15 | 12/15 | 15/15 | 3/15 | 73.7 |
| caveling2-mini-nvfp4-dspark | 7/15 | 3/15 | 6/15 | 15/15 | 0/15 | 41.7 |
| inkling2-mini-nvfp4-dspark | 10/15 | 7/15 | 8/15 | 15/15 | 1/15 | 57.3 |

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
- Prefill is not head-to-head: the Inkling family runs a smaller -ub than the Qwen arms (compute-buffer limit, hs69.8/hs69.30).
- Context and KV cache type differ per arm (adopted by gpumod-hs69.30); see README.md for the per-arm table.
- Inkling-family reasoning_effort = template default 0.9 (high). AgentWorld --gen-temp 0.6 for every arm (not Inkling's recommended 1.0).
- AgentWorld --gen-max-tokens 32768 (gpumod-8d9n): NOT comparable with older bench dirs run at 2048. reasoning_tokens on llama-server is a re-tokenization of reasoning_content (approximate).
