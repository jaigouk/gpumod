# Swift Qwen4-35B-A3B GSQ-RCO IQ3_XXS screen (xhigh + high, ISTA xhigh knowledge arm) vs qwen38-27b-pi-q4xl-mtp: coding (L1-L5, 5 iters) + AgentWorldBench (RTX 4090 eGPU, Gen1)

## TL;DR

| Model | Coding | σ | Min/Max | 95% CI | TPS | AgentWorld | VRAM idle | GGUF | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| qwen38-27b-pi-q4xl-mtp-nb | 95.0 | 11.18 | 75/100 | [81.1, 108.9] | 80.1 | 52.1 | 22942 MB | 16.4 GB | — |
| swift-qwen4-35b-gsq-iq3xxs-xhigh | 95.0 | 11.18 | 75/100 | [81.1, 108.9] | 166.2 | 41.1 | 20380 MB | 14.5 GB | — |
| swift-qwen4-35b-gsq-iq3xxs | 100.0 | 0.00 | 100/100 | [100.0, 100.0] | 165.5 | 42.5 | 20380 MB | 14.5 GB | — |
| qwen4-35b-gsq-iq3xxs-xhigh-mtp | 98.0 | 4.47 | 90/100 | [92.4, 103.6] | 165.5 | 33.9 | 20380 MB | 14.5 GB | — |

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
