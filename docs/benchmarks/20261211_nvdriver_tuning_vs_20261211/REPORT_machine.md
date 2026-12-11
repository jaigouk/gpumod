# offsets arm (gpc=180/mem=1500) — qwen38-27b-pi-q4xl-mtp, vs the 20261211 nvdriver baseline (RTX 4090 eGPU, Gen1)

## TL;DR

| Model | Coding | σ | Min/Max | 95% CI | TPS | AgentWorld | VRAM idle | GGUF | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| qwen38-27b-pi-q4xl-mtp-nb | 100.0 | 0.00 | 100/100 | [100.0, 100.0] | 80.1 | 49.3 | 22950 MB | 16.4 GB | — |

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

## Performance

Prefill = Σprompt tokens / Σprefill time; draft accept = Σaccepted / Σdrafted; max ctx = max(cached + prompt + generated) per coding level. AW throughputs are token-weighted (Σtokens / Σms) from raw server timings; older AgentWorld results without them fall back to the mean of per-request rates. Reasoning tokens are approximate on llama-server (re-tokenized text). — = not reported (legacy run or no drafter).

| Model | Prefill t/s | Draft accept | Median answer (s) | Max ctx | Median reasoning tok | AW prefill t/s | AW decode t/s | AW draft accept | AW median reasoning tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen38-27b-pi-q4xl-mtp-nb | 57.8 | 87.0% | 4.3 | 1619 | — | 1505.2 | 70.7 | 97.8% | — |

## Coding suite (L1-L5)

Per-level pass counts (of N iterations) and mean score.

| Model | L1 | L2 | L3 | L4 | L5 | Score |
|---|---:|---:|---:|---:|---:|---:|
| qwen38-27b-pi-q4xl-mtp-nb | 15/15 | 15/15 | 15/15 | 15/15 | 15/15 | 100.0 |

## AgentWorldBench (world-modeling)

Five-dimensional reference-grounded judge, 0-100 per domain.

| Model | MCP | SEARCH | TERMINAL | SWE | ANDROID | WEB | OS | Overall | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen38-27b-pi-q4xl-mtp-nb | 32.5 | 17.5 | 32.5 | 65.0 | 80.0 | 32.5 | 85.0 | 49.3 | 14/14 |

### Judge dimensions (mean 1-5)

| Model | Format | Factuality | Consistency | Realism | Quality | Judge |
|---|---:|---:|---:|---:|---:|---|
| qwen38-27b-pi-q4xl-mtp-nb | 3.64 | 2.21 | 3.00 | 3.29 | 2.71 | opus |

## Methodology caveats

- Arm OFFSETS (gpumod-erxi.2): same kernel stack as the 20261211 baseline (nvidia_rs.ko 0.2.0 (nvdriver, https://github.com/nvdriver/nvdriver) + 580.196.07 GSP, disable_cuda_p2=1) with the moderate offset tier ACTIVE: gpc_clk_offset_mhz=180 mem_clk_offset_mhz=1500, applied via temp modprobe conf + update-initramfs + reboot; /proc registry Gpc/Mem verified before the run.
- The baseline ('before') is the committed 20261211 NVDRIVER arm (docs/benchmarks/20261211_nvdriver_vs_stock/, 15 iters, decode TPS 75.70, coding prefill 76.1): same harness, preset, port 7128, llama.cpp v1.1.1, same nvdriver stack WITHOUT clock offsets (registry 0/0). Operator-approved single-fresh-arm design; the ONLY intended variable is the offset tier. The offsets were adopted on integrity/soak/revert evidence in the gpumod-erxi.1 smoke, not on benchmark numbers.
- The pi arm is qwen38-27b-pi-q4xl-mtp-nb, the same twin the 20261211 baseline arm ran (differs from the prod pick qwen38-27b-pi-q4xl-mtp :7121 only in build/port/alias). Thinking OFF; 163840 q4_0 K/V + MTP n2, FA on.
- One untimed warm-up request runs before iteration 1; major faults are logged per arm in isolation.log.
- AgentWorld --gen-temp 0.6 --gen-max-tokens 32768, judge opus — identical to the 20261211 baseline arm, so the AW guardrail comparison is apples-to-apples.
