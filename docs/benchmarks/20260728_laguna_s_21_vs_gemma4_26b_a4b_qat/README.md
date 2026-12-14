# Laguna S 2.1 (118B-A8B, Q2_K_XL) vs gemma4-26b-a4b-qat-q4 — coding (L1-L5) + AgentWorldBench (RTX 4090 eGPU, Gen1)

## TL;DR

| Model | Coding | σ | Min/Max | 95% CI | TPS | AgentWorld | VRAM idle | GGUF | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| laguna-s-2.1-q2kxl | 77.0 | 18.69 | 40/100 | [66.7, 87.3] | 16.8 | 38.8 | 22922 MB | — | LOSES on every axis: coding 77.0 (15 iters, sigma 18.7, CI [66.7,87.3]) vs gemma 98.3; TPS 16.8 vs 120.3; AgentWorld 38.8 but only @4/14 (10/14 timed out — too slow for time-bounded tasks, biased subset like the 31B precedent); VRAM 22922 MB (CPU/GPU expert split). The 118B model's advantage does NOT survive 2-bit quant on this 24 GB card. gemma4-26b stays the daily driver. |
| gemma4-26b-a4b-qat-q4 | 98.3 | 6.45 | 75/100 | [94.8, 101.9] | 120.3 | 38.6 | 19552 MB | — | BASELINE (reused 20260720): coding 98.3 (15 iters, sigma 6.45), TPS 120.3, AgentWorld 38.6 @14/14, VRAM 19552 MB. This host's daily-driver coding model. |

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
| `laguna-s-2.1-q2kxl` | `unsloth/Laguna-S-2.1-GGUF` | moe-118B-A8B | UD-Q2_K_XL | — | VIBETHINKER_CODING | 7118 |
| `gemma4-26b-a4b-qat-q4` | `unsloth/gemma-4-26B-A4B-it-qat-GGUF` | moe-26B-A4B | QAT UD-Q4_K_XL | — | GEMMA_CODING | 7110 |

## Coding suite (L1-L5)

Per-level pass counts (of N iterations) and mean score.

| Model | L1 | L2 | L3 | L4 | L5 | Score |
|---|---:|---:|---:|---:|---:|---:|
| laguna-s-2.1-q2kxl | 13/15 | 8/15 | 15/15 | 15/15 | 3/15 | 77.0 |
| gemma4-26b-a4b-qat-q4 | 15/15 | 15/15 | 14/15 | 15/15 | 15/15 | 98.3 |

> **Erratum (gpumod-ckpk, fence-v2, 2026-12-12):** `laguna-s-2.1-q2kxl/iter_03/L5` was graded on
> an earlier draft fence. The fence-v2 rule (last self-contained answer fence, gpumod-n40t.4)
> grades the final answer, which passes. Under fence-v2: L5 3/15 → 4/15. Under the current grader
> other levels of this arm may also differ, so no arm total is restated here. Stored results are
> not re-scored: `result_laguna-s-2.1-q2kxl.json`, the artifacts and every number on this page are
> as first graded. Verdict unchanged: laguna-s-2.1-q2kxl still loses to gemma4-26b-a4b-qat-q4 on
> coding, TPS and AgentWorld.
>
> **Erratum (gpumod-qeh0, grader-fix, 2026-12-14):** `laguna-s-2.1-q2kxl/iter_14/L1` was stored as a
> SyntaxError, but it is a grader-fix row (gpumod-a7v7): the stored code passes under both the
> fence-v1 and fence-v2 rules, re-validated 2026-12-14 under Python 3.13. Corrected: L1 13/15 → 14/15;
> coding mean 77.0 → 78.7. Stored results are not re-scored. Verdict unchanged: laguna-s-2.1-q2kxl
> still loses on every axis.

## AgentWorldBench (world-modeling)

Five-dimensional reference-grounded judge, 0-100 per domain.

| Model | MCP | SEARCH | TERMINAL | SWE | ANDROID | WEB | OS | Overall | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| laguna-s-2.1-q2kxl | — | 25.0 | 57.5 | — | — | 15.0 | — | 38.8 | 4/14 |
| gemma4-26b-a4b-qat-q4 | 35.0 | 27.5 | 37.5 | 100.0 | 30.0 | 12.5 | 27.5 | 38.6 | 14/14 |

### Judge dimensions (mean 1-5)

| Model | Format | Factuality | Consistency | Realism | Quality | Judge |
|---|---:|---:|---:|---:|---:|---|
| laguna-s-2.1-q2kxl | 2.50 | 2.00 | 2.75 | 3.00 | 2.50 | opus |
| gemma4-26b-a4b-qat-q4 | 3.00 | 2.14 | 2.36 | 2.93 | 2.29 | opus |

## Methodology caveats

- **laguna-s-2.1-q2kxl** AgentWorldBench coverage 4/14 — 10 sample(s) dropped (oversized prompt exceeded context, or a gen/judge error). Comparisons are over scored samples only.
- Directional comparison against a REUSED baseline (20260720), not an iso-run. Asymmetries: quant UD-Q2_K_XL (laguna) vs QAT UD-Q4_K_XL (gemma); llama.cpp b10087 (laguna, first build with the laguna arch) vs 571d0d5 (gemma); context 131072 (laguna) vs 262144 (gemma); ~8B active of 118B total (laguna, top-10/256 MoE) vs 4B active of 26B (gemma). Both --reasoning on.
- Laguna runs a CPU/GPU expert split (llama.cpp --fit on): all 49 layers on GPU with 27 partially overflowing to host mmap (CUDA0 model 18522 MiB + KV 3264 MiB + compute 598 MiB = 22440 MiB; CPU_Mapped 37675 MiB). Decode is therefore part host-bandwidth-bound across the Gen1 OCuLink link — read TPS against that, not against a full-offload card.
- TPS favors gemma (4B-active, full offload) heavily; the meaningful axis is QUALITY (coding score + AgentWorld coverage). Interpret laguna TPS against the ~124 tok/s host ceiling and the Gen1 link (cluster-setup eGPU guide).
