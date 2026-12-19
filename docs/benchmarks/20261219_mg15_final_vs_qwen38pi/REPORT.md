# FINAL RUN: Muse-Glimmer-1.5-30B (mg15-q4xl-low) vs qwen38-27b-pi — both served in-window: coding (L1-L5, 15 iters) + paired AgentWorldBench (RTX 4090 eGPU, Gen1)

## TL;DR

| Model | Coding | σ | Min/Max | 95% CI | TPS | AgentWorld | VRAM idle | GGUF | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| qwen38-27b-pi-q4xl-mtp-nb | 100.0 | 0.00 | 100/100 | [100.0, 100.0] | 80.5 | 51.8 | 22952 MB | 16.4 GB | — |
| mg15-q4xl-low | 98.3 | 6.45 | 75/100 | [94.8, 101.9] | 56.0 | 54.6 | 15956 MB | 14.6 GB | — |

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
| NVIDIA driver | 580.196.07 |
| Host RAM | 29 GiB |
| Stability defaults | GGML_CUDA_NO_PINNED=1 (template default); preflight RAM/VRAM checks |

## Models tested

| Model | Source | Architecture | Quant | GGUF | Sampler | Port |
|---|---|---|---|---:|---|---:|
| `qwen38-27b-pi-q4xl-mtp-nb` | `unsloth/Qwen3.8-27B-GGUF` | dense-27B+mtp+lora | UD-Q4_K_XL | 16.4 GB | NON_THINKING | 7128 |
| `mg15-q4xl-low` | `unsloth/Muse-Glimmer-1.5-30B-GGUF` | dense-30B+swa | UD-Q4_K_XL | 14.6 GB | MUSE_DEFAULT | 7146 |

## Performance

Prefill = Σprompt tokens / Σprefill time; draft accept = Σaccepted / Σdrafted; max ctx = max(cached + prompt + generated) per coding level. AW throughputs are token-weighted (Σtokens / Σms) from raw server timings; older AgentWorld results without them fall back to the mean of per-request rates. Reasoning tokens are approximate on llama-server (re-tokenized text). — = not reported (legacy run or no drafter).

| Model | Prefill t/s | Draft accept | Median answer (s) | Max ctx | Median reasoning tok | AW prefill t/s | AW decode t/s | AW draft accept | AW median reasoning tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen38-27b-pi-q4xl-mtp-nb | 551.3 | 88.3% | 3.8 | 1041 | — | 1501.9 | 67.9 | 97.4% | — |
| mg15-q4xl-low | — | — | 11.0 | 1642 | 238 | 2574.9 | 51.9 | — | 112 |

## Coding suite (L1-L5)

Per-level pass counts (of N iterations) and mean score.

| Model | L1 | L2 | L3 | L4 | L5 | Score |
|---|---:|---:|---:|---:|---:|---:|
| qwen38-27b-pi-q4xl-mtp-nb | 15/15 | 15/15 | 15/15 | 15/15 | 15/15 | 100.0 |
| mg15-q4xl-low | 15/15 | 15/15 | 14/15 | 15/15 | 15/15 | 98.3 |

## AgentWorldBench (world-modeling)

Five-dimensional reference-grounded judge, 0-100 per domain.

| Model | MCP | SEARCH | TERMINAL | SWE | ANDROID | WEB | OS | Overall | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen38-27b-pi-q4xl-mtp-nb | 50.0 | 20.0 | 42.5 | 52.5 | 80.0 | 32.5 | 85.0 | 51.8 | 14/14 |
| mg15-q4xl-low | 47.5 | 32.5 | 47.5 | 57.5 | 75.0 | 30.0 | 92.5 | 54.6 | 14/14 |

### Judge dimensions (mean 1-5)

| Model | Format | Factuality | Consistency | Realism | Quality | Judge |
|---|---:|---:|---:|---:|---:|---|
| qwen38-27b-pi-q4xl-mtp-nb | 3.86 | 2.36 | 3.14 | 3.29 | 2.71 | opus |
| mg15-q4xl-low | 3.93 | 2.36 | 3.21 | 3.50 | 2.93 | opus |

## Methodology caveats

- FINAL RUN (gpumod-ysa9), paired: both arms served in-window, 15 coding iterations (75 levels) each. Decision rule frozen in PREREG.md (commit 111c0d0, before artifacts): ADOPT mg15-q4xl-low iff F1 score(MG) >= score(pi) - 2.0 AND F2 >= 73/75 levels AND F3 AW(MG) >= AW(pi) - 10 AND F4 fit (ctx >= 131072, >= 1000 MiB free); else KEEP pi. Applied mechanically in verdict.md.
- Each arm runs its own sampler recipe via --sampler (pi-nb non_thinking; MG muse_default = Meta defaults). AgentWorld is protocol-sensitive; the 10-point F3 margin absorbs that mismatch (PREREG).
- Context and KV come from the presets: pi-nb 163840 q4_0 K/V + MTP (its preset); MG 131072 q8_0 K/V, text-only (no mmproj), effort low server-side; served ctx confirmed in isolation.log.
- One untimed warm-up request per arm runs before iteration 1; major faults are logged per arm in isolation.log.
