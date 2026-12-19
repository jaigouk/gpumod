# Qwen4-35B-A3B vs Gemma-4-12B on the benchmark host — coding (L1–L5), 5 arms

## Environment

| Component | Detail |
|---|---|
| Host | the benchmark host (daily desktop) |
| GPU | NVIDIA GeForce RTX 4060 Ti, **16380 MiB** (16 GB) |
| Driver | **580.196.07** (stock; nvdriver staged but not active) |
| CPU | AMD Ryzen 7 5700G (Zen3, **no AVX-512** → baseline builds) |
| RAM | 30 GB (usable ~28 GB; sidecars carve GTT) |
| Kernel | 7.0.0-48-generic |
| llama.cpp | **1.2.0-dev (build 1, commit 7b923e6)**, GNU 15.2.0, CUDA arch 89, `-DGGML_NATIVE=OFF` |
| Strata | CLI **0.2.33**, engine build **0.1.83** (`linux-x86_64-cuda-cuda13`), python 3.12.15 |
| Context | 131072 (128k) for all Qwen4 arms; Gemma served at 262144 |

15-iteration L1–L5 coding suite. All arms run sequentially (16 GB VRAM cannot hold two at once).

## TL;DR — all 5 arms, sorted by decode speed

| Model | Coding | σ | Min/Max | 95% CI | TPS | VRAM | Draft acc | Role |
|---|---:|---:|---|---:|---:|---:|---:|---|
| gemma4-12b-qat-mtp-q4 | **100.0** | 0.0 | 100/100 | [100.0, 100.0] | 78.7 | 13636 MB | 62.7% | **DEFAULT** |
| strata-compact | 95.7 | 9.2 | 75/100 | [90.6, 100.8] | **89.7** | 15231 MB | 71.2% | faster alt |
| swift-qwen4-…-iq2s | 98.3 | 6.5 | 75/100 | [94.8, 101.9] | 66.2 | 13773 MB | — | — |
| swift-qwen4-…-iq3xxs-moe | 96.0 | 10.7 | 65/100 | [90.1, 101.9] | 55.8 | 14756 MB | — | — |
| swift-qwen4-…-iq3xxs-base | 95.3 | 10.8 | 65/100 | [89.4, 101.3] | 31.5 | 4235 MB | — | — |

## Verdict

**Verdict: KEEP `gemma4-12b-qat-mtp-q4` as the benchmark host's day-to-day coding model.** It is the only arm that scores a perfect **100.0 in every one of the 15 runs (σ 0.0)**, carries **2× the context** (262k vs 128k), uses **less VRAM** (13636 vs 15231 MB), and runs on the **proven k3s/llama.cpp stack**. Strata Compact is faster (+14% decode) but trades away quality, consistency, context, and runtime reliability.

Strata Compact was evaluated as the speed-focused challenger and **rejected as the default**: it is the fastest arm (89.7 t/s) but scores 95.7 with σ 9.2 (two runs dipped to 75), uses 93% of the card, runs on the Strata engine that **hard-froze the benchmark host on the Balanced pack**, and halves the context. The +11 t/s gain does not outweigh those costs for a daily coding driver.

Head-to-head (default vs fastest challenger):

| Metric | Gemma (DEFAULT) | Strata Compact (faster alt) | Δ |
|---|---:|---:|---|
| Coding mean | **100.0** | 95.7 | Gemma +4.3 |
| Consistency (σ) | **0.0** | 9.2 | Gemma far better |
| Worst iteration | **100** | 75 | Gemma better |
| Decode TPS | 78.7 | **89.7** | Strata +14% |
| Draft acceptance | 62.7% | **71.2%** | Strata +8.5 pt |
| VRAM @128k | **13636 MB** | 15231 MB | Gemma −1595 MB |
| Context | **262144** | 131072 | Gemma 2× |
| Runtime | **k3s/llama.cpp (proven)** | Strata (froze on Balanced) | Gemma safer |

**When Strata Compact would win:** if raw decode throughput is the binding constraint and 95.7 quality + 128k context are acceptable. It is the fallback speed option, not the default.

## Per-level pass rate (% of iterations passed)

| Level | Gemma | Strata Compact | IQ2_S | IQ3_XXS-moe | IQ3_XXS-base |
|---|---:|---:|---:|---:|---:|
| L1 Basic Queue | 100 | 93 | 100 | 100 | 93 |
| L2 Retry with Backoff | 100 | 100 | 100 | 100 | 93 |
| L3 Priority Queue | 100 | 93 | 93 | 87 | 100 |
| L4 Concurrency Bug Fix | 100 | 93 | 100 | 100 | 100 |
| L5 Compose Job+Retry+Queue | 100 | 100 | 100 | 93 | 87 |

Gemma passes every level every run. Strata Compact's misses are spread thin (L1/L3/L4 at 93%) — sampling variance at temp 1.0, not a capability cliff.

## Per-iteration scores (15 runs each)

| Arm | Iteration scores |
|---|---|
| Gemma | 100 ×15 |
| Strata Compact | 100, 85, 75, 100, 75, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100 |
| IQ2_S | 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 75, 100, 100 |
| IQ3_XXS-moe | 100, 100, 75, 100, 100, 100, 100, 100, 100, 100, 100, 100, 65, 100, 100 |
| IQ3_XXS-base | 65, 100, 100, 100, 100, 90, 100, 100, 75, 100, 100, 100, 100, 100, 100 |

## Charts

![Coding suite per-level pass rate](charts/coding_levels.png)

![Generation throughput (TPS)](charts/tps.png)

## Setup

- **Host:** the benchmark host, RTX 4060 Ti 16 GB (16380 MiB), 30 GB RAM, driver 580.196.07, kernel 7.0.0-48-generic, Ryzen 7 5700G (Zen3, no AVX-512).
- **llama.cpp:** v1.2.0-dev (commit 7b923e6), CUDA arch 89, native OFF (AVX-512 SIGILLs on Zen3). Qwen4 arms served from host with `--ple` ngram table (Q8_0).
- **Strata:** CLI 0.2.33, engine 0.1.83 cuda13. Compact pack (~11.5 GB weights) fits VRAM whole; Balanced (23 GB) overflowed RAM and froze the box. Strata ignores the request `model` field; QWEN4_THINKING sampler (temp 1.0, top_p 0.95, top_k 20).
- **Arms run sequentially** (16 GB VRAM). Gemma run AS-IS from the k3s stack after a Flux-sanctioned reclaim.
- **Harness:** `scripts/run_qwen36_benchmark.py` (L1–L5, 15 iterations, max-tokens 32768). finish_reason honored (gpumod-dkvl), normalizer fix in place (gpumod-p5lb).

## Models tested

| Model | Source | Architecture | Quant/pack | Serving |
|---|---|---|---|---|
| `gemma4-12b-qat-mtp-q4` | `unsloth/gemma-4-12B-it-qat-GGUF` | dense-12B + MTP n4 | QAT UD-Q4_K_XL | k3s, ctx 262144, parallel 2, q8_0 KV, :31107 |
| `qwen4-35b-a3b-strata-compact` | `strata-engine/Qwen4-35B-A3B-Strata` | moe-35B-A3B + MTP sidecar | Strata Compact pack | host :7131, ctx 131072, vision off |
| `swift-qwen4-…-iq2s` | `ukisai/Swift-Qwen4-35B-A3B-GGUF` | moe-35B-A3B + engram-ngram | IQ2_S + ngram Q8_0 (`--ple`) | host :7130, ctx 131072, full offload |
| `swift-qwen4-…-iq3xxs-moe` | same weights | moe-35B-A3B + engram-ngram | IQ3_XXS + ngram Q8_0 (`--ple`) | host :7129, ctx 131072, `-n-cpu-moe 20 --moe-cache-mib 2048` |
| `swift-qwen4-…-iq3xxs-base` | same weights | moe-35B-A3B + engram-ngram | IQ3_XXS + ngram Q8_0 (`--ple`) | host :7127, ctx 131072, `-ot exps=CPU` |

## Methodology caveats

- **Strata Balanced froze the benchmark host** (RAM overflow on the 23 GB pack; sudden hang, no OOM-killer dump; hard reboot). Compact avoided it by fitting VRAM whole. The Strata runtime is less proven than k3s/llama.cpp — a reason it is not the default.
- **Not quant-vs-quant:** Qwen4 arms run IQ2_S/IQ3_XXS/Strata-Compact on the benchmark host; the eGPU host's published Qwen4 baseline uses IQ4_XS on a 4090. The delta vs the eGPU host is the quant **and** the host **and** the placement.
- **Placement was the dominant early lever:** IQ3_XXS baseline 31.5 → partial-MoE 55.8 t/s (+77%) at equal accuracy. Strata Compact's 89.7 t/s comes from whole-VRAM residency + MTP drafting (71.2% accept), a different mechanism.
- **Coding suite ceiling:** Gemma's perfect 100.0 may be a ceiling effect (suite under-stresses). The owner's lived experience is the tie-breaker; the suite is the speed/consistency evidence.
- **Context:** Gemma 262144 vs all Qwen4 arms 131072 (128k is the pi-prompt requirement on the benchmark host).