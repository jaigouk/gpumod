# nvdriver (nvidia_rs.ko) vs stock — qwen38-27b-pi-q4xl-mtp, same model same harness (RTX 4090 eGPU, Gen1)

## TL;DR

| Model | Coding | σ | Min/Max | 95% CI | TPS | AgentWorld | VRAM idle | GGUF | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| qwen38pi-nb [STOCK 20261204] | 99.0 | 3.87 | 85/100 | [96.9, 101.1] | 70.0 | 57.5 | 22960 MB | 16.4 GB | — |
| qwen38pi-nb [NVDRIVER 20261211] | 100.0 | 0.00 | 100/100 | [100.0, 100.0] | 75.7 | 53.6 | 22952 MB | 16.4 GB | — |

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
| `qwen38pi-nb [STOCK 20261204]` | `unsloth/Qwen3.8-27B-GGUF` | dense-27B+mtp+lora | UD-Q4_K_XL | 16.4 GB | temp=0.7/top_k=20 | 7128 |
| `qwen38pi-nb [NVDRIVER 20261211]` | `unsloth/Qwen3.8-27B-GGUF` | dense-27B+mtp+lora | UD-Q4_K_XL | 16.4 GB | temp=0.7/top_k=20 | 7128 |

## Performance

Prefill = Σprompt tokens / Σprefill time; draft accept = Σaccepted / Σdrafted; max ctx = max(cached + prompt + generated) per coding level. AW throughputs are token-weighted (Σtokens / Σms) from raw server timings; older AgentWorld results without them fall back to the mean of per-request rates. Reasoning tokens are approximate on llama-server (re-tokenized text). — = not reported (legacy run or no drafter).

| Model | Prefill t/s | Draft accept | Median answer (s) | Max ctx | Median reasoning tok | AW prefill t/s | AW decode t/s | AW draft accept | AW median reasoning tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen38pi-nb [STOCK 20261204] | 31.0 | 88.8% | 5.2 | 978 | — | 1322.7 | 61.4 | 97.7% | — |
| qwen38pi-nb [NVDRIVER 20261211] | 76.1 | 85.7% | 4.9 | 1323 | — | 1460.2 | 64.5 | 99.0% | — |

## Coding suite (L1-L5)

Per-level pass counts (of N iterations) and mean score.

| Model | L1 | L2 | L3 | L4 | L5 | Score |
|---|---:|---:|---:|---:|---:|---:|
| qwen38pi-nb [STOCK 20261204] | 15/15 | 15/15 | 15/15 | 14/15 | 15/15 | 99.0 |
| qwen38pi-nb [NVDRIVER 20261211] | 15/15 | 15/15 | 15/15 | 15/15 | 15/15 | 100.0 |

## AgentWorldBench (world-modeling)

Five-dimensional reference-grounded judge, 0-100 per domain.

| Model | MCP | SEARCH | TERMINAL | SWE | ANDROID | WEB | OS | Overall | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen38pi-nb [STOCK 20261204] | 50.0 | 32.5 | 47.5 | 62.5 | 87.5 | 27.5 | 95.0 | 57.5 | 14/14 |
| qwen38pi-nb [NVDRIVER 20261211] | 30.0 | 12.5 | 45.0 | 95.0 | 82.5 | 27.5 | 82.5 | 53.6 | 14/14 |

### Judge dimensions (mean 1-5)

| Model | Format | Factuality | Consistency | Realism | Quality | Judge |
|---|---:|---:|---:|---:|---:|---|
| qwen38pi-nb [STOCK 20261204] | 4.00 | 2.57 | 3.29 | 3.57 | 3.07 | opus |
| qwen38pi-nb [NVDRIVER 20261211] | 3.79 | 2.50 | 3.21 | 3.36 | 2.86 | opus |

## Methodology caveats

- Two arms of ONE model: qwen38-27b-pi-q4xl-mtp-nb. STOCK = committed 20261204 run (nvidia.ko 580.159.03); NVDRIVER = 20261211 run (nvidia_rs.ko 0.2.0 + 580.196.07 GSP, disable_cuda_p2=1). Arm labels patched into JSON copies for chart separation; numbers are the committed artifacts unmodified.
- Decision metric (pre-registered, gpumod-etq5.4): coding decode TPS. ADOPT iff mean_TPS(nvdriver) > 1.05 x mean_TPS(stock): 75.70 > 73.55 = 1.05 x 70.04 -> ADOPT.
- Headline improvement is coding prefill: 31.0 -> 76.1 t/s (x2.45); AgentWorld prefill 1322.7 -> 1460.2 (+10.4%).
- Setup table reflects the host at the NVDRIVER run; the STOCK arm's setup is in docs/benchmarks/20261204_qwen4_35b_a3b_vs_qwen38pi/REPORT.md.
