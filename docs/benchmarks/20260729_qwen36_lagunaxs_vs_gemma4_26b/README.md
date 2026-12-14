# Qwen3.6 MTP (27B + 35B-A3B) + Laguna XS 2.1 vs gemma4-26b-a4b-qat-q4 — coding (L1-L5) + AgentWorldBench (RTX 4090 eGPU, Gen1)

## TL;DR

| Model | Coding | σ | Min/Max | 95% CI | TPS | AgentWorld | VRAM idle | GGUF | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| qwen36-27b-mtp-q4 | 94.7 | 9.54 | 75/100 | [89.4, 99.9] | 74.3 | 20.7 | 20361 MB | — | Coding 94.7 (sigma 9.54, CI [89.4,99.9]) — near-parity with gemma 98.3 (CIs overlap); TPS 74.3 (dense 27B, slowest of the field); AgentWorld 20.7 @7/14 (half the samples failed to score). Coding ~ties but TPS and AgentWorld lose. Not a daily-driver replacement. |
| qwen36-35b-a3b-mtp-iq4xs | 91.0 | 11.98 | 75/100 | [84.4, 97.6] | 130.3 | 19.6 | 19761 MB | — | Fastest (TPS 130.3, MTP 82% accept); coding 91.0 (sigma 11.98, CI [84.4,97.6]); AgentWorld 19.6 @14/14 (weakest). Speed champion, but coding and AgentWorld both fall below gemma. Not a replacement. |
| laguna-xs-2.1-q4km | 71.0 | 20.46 | 40/100 | [59.7, 82.3] | 110.5 | 30.7 | 22946 MB | — | Coding 71.0 (sigma 20.46, high variance, CI [59.7,82.3]) — weakest of the field; TPS 110.5 (full offload, no MTP); AgentWorld 30.7 @14/14 (2nd after gemma). Poolside Q4_K_M coding quality disappoints; world-modeling respectable. Not a coding-driver replacement. |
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
| GPU | NVIDIA GeForce RTX 4090, 24564 MiB (eGPU over OCuLink, pinned to PCIe Gen1 — see caveats) |
| Host RAM | 29 GiB (~28.6 usable; shared with Vulkan iGPU embedding/reranking sidecars) |
| llama.cpp | 5839ba3 (qwen arms) / b10087 (laguna-xs, laguna arch) |
| Memory pinning | Pinned host memory ON (presets `no_pinned: false` — the eGPU needs pinned transfers; the GGML_CUDA_NO_PINNED=1 template default is overridden) |
| AgentWorld judge | Claude Opus 4.8 (`claude-opus-4-8`, via `claude -p`) |
| Stability | preflight RAM/VRAM checks; eGPU link-integrity check PASS pre/post |

## Models tested

| Model | Source | Architecture | Quant | GGUF | Sampler | Port |
|---|---|---|---|---:|---|---:|
| `qwen36-27b-mtp-q4` | `unsloth/Qwen3.6-27B-MTP-GGUF` | dense-27B+mtp | UD-Q4_K_XL | — | THINKING_CODING | 7102 |
| `qwen36-35b-a3b-mtp-iq4xs` | `unsloth/Qwen3.6-35B-A3B-MTP-GGUF` | moe-35B-A3B+mtp | UD-IQ4_XS | — | THINKING_CODING | 7103 |
| `laguna-xs-2.1-q4km` | `poolside/Laguna-XS-2.1-GGUF` | moe-33B-A3B | Q4_K_M | — | VIBETHINKER_CODING | 7119 |
| `gemma4-26b-a4b-qat-q4` | `unsloth/gemma-4-26B-A4B-it-qat-GGUF` | moe-26B-A4B | QAT UD-Q4_K_XL | — | GEMMA_CODING | 7110 |

## Coding suite (L1-L5)

Per-level pass counts (of N iterations) and mean score.

| Model | L1 | L2 | L3 | L4 | L5 | Score |
|---|---:|---:|---:|---:|---:|---:|
| qwen36-27b-mtp-q4 | 13/15 | 15/15 | 15/15 | 13/15 | 15/15 | 94.7 |
| qwen36-35b-a3b-mtp-iq4xs | 11/15 | 14/15 | 15/15 | 15/15 | 14/15 | 91.0 |
| laguna-xs-2.1-q4km | 12/15 | 6/15 | 12/15 | 15/15 | 9/15 | 71.0 |
| gemma4-26b-a4b-qat-q4 | 15/15 | 15/15 | 14/15 | 15/15 | 15/15 | 98.3 |

> **Erratum (gpumod-ckpk, fence-v2, 2026-12-12):** `qwen36-27b-mtp-q4/iter_10/L4` was graded on
> an earlier draft fence. The fence-v2 rule (last self-contained answer fence, gpumod-n40t.4)
> grades the final answer, which passes. Under fence-v2: L4 13/15 → 14/15. Under the current
> grader other levels of this arm may also differ, so no arm total is restated here. Stored
> results are not re-scored: `result_qwen36-27b-mtp-q4.json`, the artifacts and every number on
> this page are as first graded. Verdict unchanged: qwen36-27b-mtp-q4 stays near-parity with gemma
> on coding but loses on TPS and AgentWorld, so it is not a daily-driver replacement.
>
> **Erratum (gpumod-bnbi, grader-fix, 2026-12-14):** all 22 stored-fail levels in this bench are
> grader-fix rows (gpumod-hs69.33: unfenced Python content now graded; gpumod-a7v7: longest
> parsing fence replaces first-fence-wins; source:
> `docs/research/20261214_grader_corpus_stored_vs_v1/`). Under the current grader the coding
> scores correct to: laguna-xs-2.1-q4km 71.0 → 92.7 (per-level L1 15/15, L2 11/15, L3 15/15,
> L5 14/15), qwen36-35b-a3b-mtp-iq4xs 91.0 → 98.3 (ties gemma4-26b-a4b-qat-q4's 98.3),
> qwen36-27b-mtp-q4 94.7 → 96.3. The phrases "coding-quality step-down" (qwen36-35b-a3b-mtp)
> and "disappoints on coding" (laguna-xs) in this README no longer hold. Stored results are
> not re-scored and every original number above stays as first graded. Verdict unchanged:
> KEEP gemma4-26b-a4b-qat-q4 stands on AgentWorld (38.6 vs at most 30.7).

## AgentWorldBench (world-modeling)

Five-dimensional reference-grounded judge, 0-100 per domain.

| Model | MCP | SEARCH | TERMINAL | SWE | ANDROID | WEB | OS | Overall | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen36-27b-mtp-q4 | — | 10.0 | 42.5 | — | 15.0 | 5.0 | 20.0 | 20.7 | 7/14 |
| qwen36-35b-a3b-mtp-iq4xs | 47.5 | 7.5 | 22.5 | 12.5 | 35.0 | 12.5 | 0.0 | 19.6 | 14/14 |
| laguna-xs-2.1-q4km | 5.0 | 22.5 | 52.5 | 15.0 | 30.0 | 30.0 | 60.0 | 30.7 | 14/14 |
| gemma4-26b-a4b-qat-q4 | 35.0 | 27.5 | 37.5 | 100.0 | 30.0 | 12.5 | 27.5 | 38.6 | 14/14 |

### Judge dimensions (mean 1-5)

| Model | Format | Factuality | Consistency | Realism | Quality | Judge |
|---|---:|---:|---:|---:|---:|---|
| qwen36-27b-mtp-q4 | 2.29 | 1.86 | 1.57 | 2.00 | 1.43 | opus |
| qwen36-35b-a3b-mtp-iq4xs | 2.50 | 1.14 | 1.71 | 2.07 | 1.50 | opus |
| laguna-xs-2.1-q4km | 2.50 | 1.93 | 2.14 | 2.57 | 2.00 | opus |
| gemma4-26b-a4b-qat-q4 | 3.00 | 2.14 | 2.36 | 2.93 | 2.29 | opus |

## Recommendation

**Keep `gemma4-26b-a4b-qat-q4` as this host's daily-driver coding model.** None of the
three fully-resident challengers beats it overall:

| Axis | gemma4-26b (base) | qwen36-27b-mtp | qwen36-35b-a3b-mtp | laguna-xs-2.1 |
|---|---:|---:|---:|---:|
| Coding score (15 iters) | **98.3** | 94.7 | 91.0 | 71.0 |
| Coding σ (stability) | **6.45** | 9.54 | 11.98 | 20.46 |
| AgentWorld (coverage) | **38.6** (14/14) | 20.7 (7/14) | 19.6 (14/14) | 30.7 (14/14) |
| Decode TPS | 120.3 | 74.3 | **130.3** | 110.5 |

- **gemma4-26b** wins quality outright: highest coding (98.3, tightest σ 6.45) and highest
  AgentWorld (38.6), at a competitive 120 TPS. The QAT quant pays off.
- **qwen36-27b-mtp** is the closest on coding (94.7, CI [89.4,99.9] overlaps gemma's) but
  the dense 27B is the slowest (74 TPS) and AgentWorld collapses (20.7, half the samples
  failed). Near-parity coding is not enough when TPS and world-modeling both lose.
- **qwen36-35b-a3b-mtp** is the speed champion (130 TPS, MTP 82% acceptance) with decent
  coding (91.0), but the weakest AgentWorld (19.6). The pick *if* raw throughput were the
  priority and a coding-quality step-down were acceptable — it is not the bar here.
- **laguna-xs-2.1** disappoints on coding (71.0, high variance — the poolside Q4_K_M quant
  is the likely culprit) though its AgentWorld (30.7) is a respectable 2nd.

**The residency lesson (vs gpumod-3kf7):** all three challengers are fully GPU-resident and
decode at 74-130 TPS, versus the CPU-split Laguna S 2.1 Q2 at 16.8 TPS. On this 24 GB card,
**full VRAM residency — not raw model size — is what buys speed.** A 118B model only makes
sense here if a quant fits the card; once it spills to CPU over the Gen1 link, it loses on
every axis. The frontier for this host is "best model that fully fits," and that remains
gemma4-26b-a4b-qat.

## Methodology caveats

- **qwen36-27b-mtp-q4** AgentWorldBench coverage 7/14 — 7 sample(s) dropped (oversized prompt exceeded context, or a gen/judge error). Comparisons are over scored samples only.
- Directional comparison against a REUSED baseline (20260720), not an iso-run. Asymmetries: quant UD-Q4_K_XL (27b) / UD-IQ4_XS (35b) / Q4_K_M (laguna-xs) vs QAT UD-Q4_K_XL (gemma); builds 5839ba3 (qwen) / b10087 (laguna-xs) vs 571d0d5 (gemma); arch dense-27B+MTP / moe-35B-A3B+MTP / laguna moe-33B-A3B vs moe-26B-A4B (gemma). All --reasoning on.
- qwen arms use MTP speculative decoding (--spec-type draft-mtp --spec-draft-n-max 2): ~1.4-2x (dense 27b) / ~1.15-1.25x (MoE 35b) speedup, no accuracy loss (Unsloth). laguna-xs and gemma have NO spec decode. Each model at its OWN recommended sampler (qwen THINKING_CODING temp 0.6; laguna-xs LAGUNA_CODING temp 1.0; gemma GEMMA_CODING temp 1.0 + rep-pen 1.05) — not iso-sampler, by design.
- All three challengers are FULLY GPU-resident (no CPU split) — decode is GPU-bound, Gen1 affects load only. Contrast the CPU-split Laguna S 2.1 Q2 (gpumod-3kf7: coding 77.0/sigma 18.7 @16.8 TPS, AgentWorld 38.8 @4/14 — lost on every axis).
- TPS favors the MTP models; the meaningful axis is QUALITY (coding score + AgentWorld coverage). Interpret TPS against the ~124 tok/s host ceiling and the Gen1 link (cluster-setup eGPU guide).
