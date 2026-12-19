# Muse-Glimmer-1.5-30B (UD-Q4_K_XL) screen vs qwen38-27b-pi-q4xl-mtp: coding (L1-L5, 5 iters) + AgentWorldBench (RTX 4090 eGPU, Gen1)

## TL;DR

| Model | Coding | σ | Min/Max | 95% CI | TPS | AgentWorld | VRAM idle | GGUF | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| mg15-q4xl-xhigh | 95.0 | 11.18 | 75/100 | [81.1, 108.9] | 55.2 | 59.6 | 15947 MB | 14.6 GB | — |
| mg15-q4xl-low | 100.0 | 0.00 | 100/100 | [100.0, 100.0] | 56.0 | 53.6 | 15953 MB | 14.6 GB | — |
| qwen38-27b-pi-q4xl-mtp-nb | 97.0 | 6.71 | 85/100 | [88.7, 105.3] | 69.1 | 47.5 | 22958 MB | 16.4 GB | — |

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
| `mg15-q4xl-xhigh` | `unsloth/Muse-Glimmer-1.5-30B-GGUF` | dense-30B+swa | UD-Q4_K_XL | 14.6 GB | MUSE_DEFAULT | 7143 |
| `mg15-q4xl-low` | `unsloth/Muse-Glimmer-1.5-30B-GGUF` | dense-30B+swa | UD-Q4_K_XL | 14.6 GB | MUSE_DEFAULT | 7146 |
| `qwen38-27b-pi-q4xl-mtp-nb` | `unsloth/Qwen3.8-27B-GGUF` | dense-27B+mtp+lora | UD-Q4_K_XL | 16.4 GB | NON_THINKING | 7128 |

## Performance

Prefill = Σprompt tokens / Σprefill time; draft accept = Σaccepted / Σdrafted; max ctx = max(cached + prompt + generated) per coding level. AW throughputs are token-weighted (Σtokens / Σms) from raw server timings; older AgentWorld results without them fall back to the mean of per-request rates. Reasoning tokens are approximate on llama-server (re-tokenized text). — = not reported (legacy run or no drafter).

| Model | Prefill t/s | Draft accept | Median answer (s) | Max ctx | Median reasoning tok | AW prefill t/s | AW decode t/s | AW draft accept | AW median reasoning tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mg15-q4xl-xhigh | — | — | 84.6 | 11841 | 4452 | 2569.6 | 52.0 | — | 1906 |
| mg15-q4xl-low | — | — | 10.9 | 1481 | 285 | 2577.9 | 51.8 | — | 107 |
| qwen38-27b-pi-q4xl-mtp-nb | 428.1 | 87.1% | 4.9 | 1426 | — | 1316.4 | 57.1 | 96.5% | — |

## Coding suite (L1-L5)

Per-level pass counts (of N iterations) and mean score.

| Model | L1 | L2 | L3 | L4 | L5 | Score |
|---|---:|---:|---:|---:|---:|---:|
| mg15-q4xl-xhigh | 4/5 | 5/5 | 5/5 | 5/5 | 5/5 | 95.0 |
| mg15-q4xl-low | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 100.0 |
| qwen38-27b-pi-q4xl-mtp-nb | 5/5 | 5/5 | 5/5 | 4/5 | 5/5 | 97.0 |

## AgentWorldBench (world-modeling)

Five-dimensional reference-grounded judge, 0-100 per domain.

| Model | MCP | SEARCH | TERMINAL | SWE | ANDROID | WEB | OS | Overall | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mg15-q4xl-xhigh | 50.0 | 42.5 | 70.0 | 60.0 | 75.0 | 30.0 | 90.0 | 59.6 | 14/14 |
| mg15-q4xl-low | 45.0 | 30.0 | 40.0 | 57.5 | 80.0 | 27.5 | 95.0 | 53.6 | 14/14 |
| qwen38-27b-pi-q4xl-mtp-nb | 30.0 | 17.5 | 42.5 | 50.0 | 75.0 | 32.5 | 85.0 | 47.5 | 14/14 |

### Judge dimensions (mean 1-5)

| Model | Format | Factuality | Consistency | Realism | Quality | Judge |
|---|---:|---:|---:|---:|---:|---|
| mg15-q4xl-xhigh | 4.14 | 2.71 | 3.36 | 3.57 | 3.14 | opus |
| mg15-q4xl-low | 4.00 | 2.36 | 3.07 | 3.36 | 2.93 | opus |
| qwen38-27b-pi-q4xl-mtp-nb | 3.57 | 2.29 | 2.86 | 3.14 | 2.64 | opus |

## Methodology caveats

- SCREEN, not the final run: 5 coding iterations per MG arm (25 levels). Rule (PREREG gpumod-9gci, committed before artifacts): eligible iff 25/25 levels AND AgentWorld >= 37.5 AND fit (ctx >= 131072 or justified 65536, needles found, >= 1000 MiB free). >= 1 eligible arm -> ADOPT-candidate + final-run ticket; 0 -> KEEP pi, final run skipped (futility stop).
- Baseline pi is the STORED 20261205 screen (qwen38-27b-pi-q4xl-mtp-nb, own non_thinking recipe, ctx 163840): NOT re-served. Stored results are never re-scored in place. gpumod-ckpk erratum: the stored pi screen graded 24/25 with an extractor artefact (25/25 under fence-v2); the MG arms run fence-v2, so the comparison carries that grader mismatch — annotated in verdict.md.
- AgentWorld runs the deciding protocol only: each arm's own sampler recipe via --sampler (MG arms muse_default = Meta defaults temp 1.0/top_p 0.95/top_k 64). AW is protocol-sensitive (pi scored 47.5 own recipe / 57.5 under q545 --gen-temp 0.6); the 10-point bar absorbs that mismatch (PREREG).
- Context and KV come from the presets: MG arms 131072 q8_0 K/V, text-only (no mmproj), reasoning effort xhigh/low server-side via --chat-template-kwargs; served ctx confirmed in isolation.log.
- One untimed warm-up request per arm runs before iteration 1; major faults are logged per arm in isolation.log.
