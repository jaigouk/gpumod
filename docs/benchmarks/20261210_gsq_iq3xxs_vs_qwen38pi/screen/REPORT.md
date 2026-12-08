# Qwen4-35B-A3B GSQ-RCO IQ3_XXS screen (incl. post-hoc xhigh arm) vs qwen38-27b-pi-q4xl-mtp: coding (L1-L5, 5 iters) + AgentWorldBench (RTX 4090 eGPU, Gen1)

## TL;DR

| Model | Coding | σ | Min/Max | 95% CI | TPS | AgentWorld | VRAM idle | GGUF | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| qwen38-27b-pi-q4xl-mtp-nb | 97.0 | 6.71 | 85/100 | [88.7, 105.3] | 69.0 | 58.9 | 22952 MB | 16.4 GB | — |
| qwen4-35b-gsq-iq3xxs | 95.0 | 11.18 | 75/100 | [81.1, 108.9] | 106.3 | 46.4 | 22824 MB | 14.5 GB | — |
| qwen4-35b-gsq-iq3xxs-low | 98.0 | 4.47 | 90/100 | [92.4, 103.6] | 106.9 | 42.1 | 22824 MB | 14.5 GB | — |
| qwen4-35b-gsq-iq3xxs-xhigh | 100.0 | 0.00 | 100/100 | [100.0, 100.0] | 106.1 | 38.2 | 22824 MB | 14.5 GB | — |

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
| `qwen38-27b-pi-q4xl-mtp-nb` | `unsloth/Qwen3.8-27B-GGUF` | dense-27B+mtp+lora | UD-Q4_K_XL | 16.4 GB | NON_THINKING | 7128 |
| `qwen4-35b-gsq-iq3xxs` | `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` | moe-35B-A3B+engram-ngram | IQ3_XXS + ngram Q8_0 | 14.5 GB | QWEN4_THINKING | 7134 |
| `qwen4-35b-gsq-iq3xxs-low` | `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` | moe-35B-A3B+engram-ngram | IQ3_XXS + ngram Q8_0 | 14.5 GB | QWEN4_THINKING | 7135 |
| `qwen4-35b-gsq-iq3xxs-xhigh` | `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` | moe-35B-A3B+engram-ngram | IQ3_XXS + ngram Q8_0 | 14.5 GB | QWEN4_THINKING | 7136 |

## Performance

Prefill = Σprompt tokens / Σprefill time; draft accept = Σaccepted / Σdrafted; max ctx = max(cached + prompt + generated) per coding level. AW throughputs are token-weighted (Σtokens / Σms) from raw server timings; older AgentWorld results without them fall back to the mean of per-request rates. Reasoning tokens are approximate on llama-server (re-tokenized text). — = not reported (legacy run or no drafter).

| Model | Prefill t/s | Draft accept | Median answer (s) | Max ctx | Median reasoning tok | AW prefill t/s | AW decode t/s | AW draft accept | AW median reasoning tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen38-27b-pi-q4xl-mtp-nb | 75.6 | 87.8% | 5.4 | 1121 | — | 1322.5 | 58.2 | 96.2% | — |
| qwen4-35b-gsq-iq3xxs | 411.0 | — | 24.4 | 5142 | 1156 | 4009.5 | 91.1 | — | 21 |
| qwen4-35b-gsq-iq3xxs-low | 363.5 | — | 13.1 | 4726 | 319 | 4010.1 | 93.5 | — | 25 |
| qwen4-35b-gsq-iq3xxs-xhigh | 408.5 | — | 29.8 | 5876 | 1613 | 4000.7 | 89.6 | — | 22 |

## Coding suite (L1-L5)

Per-level pass counts (of N iterations) and mean score.

| Model | L1 | L2 | L3 | L4 | L5 | Score |
|---|---:|---:|---:|---:|---:|---:|
| qwen38-27b-pi-q4xl-mtp-nb | 5/5 | 5/5 | 5/5 | 4/5 | 5/5 | 97.0 |
| qwen4-35b-gsq-iq3xxs | 5/5 | 4/5 | 5/5 | 5/5 | 5/5 | 95.0 |
| qwen4-35b-gsq-iq3xxs-low | 5/5 | 5/5 | 5/5 | 5/5 | 4/5 | 98.0 |
| qwen4-35b-gsq-iq3xxs-xhigh | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 100.0 |

## AgentWorldBench (world-modeling)

Five-dimensional reference-grounded judge, 0-100 per domain.

| Model | MCP | SEARCH | TERMINAL | SWE | ANDROID | WEB | OS | Overall | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen38-27b-pi-q4xl-mtp-nb | 52.5 | 32.5 | 47.5 | 97.5 | 75.0 | 27.5 | 80.0 | 58.9 | 14/14 |
| qwen4-35b-gsq-iq3xxs | 35.0 | 32.5 | 32.5 | 27.5 | 65.0 | 37.5 | 95.0 | 46.4 | 14/14 |
| qwen4-35b-gsq-iq3xxs-low | 27.5 | 20.0 | 12.5 | 100.0 | 50.0 | 35.0 | 50.0 | 42.1 | 14/14 |
| qwen4-35b-gsq-iq3xxs-xhigh | 25.0 | 22.5 | 7.5 | 52.5 | 47.5 | 40.0 | 72.5 | 38.2 | 14/14 |

### Judge dimensions (mean 1-5)

| Model | Format | Factuality | Consistency | Realism | Quality | Judge |
|---|---:|---:|---:|---:|---:|---|
| qwen38-27b-pi-q4xl-mtp-nb | 4.07 | 2.57 | 3.43 | 3.64 | 3.07 | opus |
| qwen4-35b-gsq-iq3xxs | 3.64 | 2.14 | 3.07 | 3.00 | 2.43 | opus |
| qwen4-35b-gsq-iq3xxs-low | 3.29 | 2.14 | 2.93 | 2.79 | 2.29 | opus |
| qwen4-35b-gsq-iq3xxs-xhigh | 3.07 | 2.00 | 2.71 | 2.71 | 2.14 | opus |

## Methodology caveats

- SCREEN, not the final run: 5 coding iterations per arm (25 levels). Promotion rule: 25/25 levels AND E2 AND AgentWorld >= AW(pi) - 10 (promotion.json, gpumod.benchmarks.screen_promotion); the final ADOPT/KEEP rule is quality-first-v1 (gpumod-n40t.2).
- All arms on llama.cpp v1.1.1. The pi arm is qwen38-27b-pi-q4xl-mtp-nb, a twin of the production pick that differs only in build/port/alias; thinking OFF.
- AgentWorld runs the deciding protocol only: each arm's own sampler recipe via --sampler (pi-nb non_thinking; all GSQ arms qwen4_thinking, temp 1.0 = the card defaults). --gen-max-tokens 32768.
- Context and KV come from the presets: GSQ arms 524288 q8_0 K/V, --ple ngram Q8_0 (lazy CPU mmap, PLE-only), NO MTP (smoke ladder rejected it) while pi runs MTP n2 at 163840 q4_0 K/V (its preset, qwen38-27b-pi-q4xl-mtp-nb.yaml).
- The -low arm sets reasoning_effort low server-side; the -xhigh arm (post-hoc disclosure arm, gpumod-us6p: the card's numbers are measured at xhigh) sets reasoning_effort xhigh the same way — it was not part of the pre-registered screen pair, so its rows read as a disclosure, not a rule edit. One untimed warm-up request per arm runs before iteration 1; major faults are logged per arm in isolation.log.
