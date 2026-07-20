# Gemma 4 26B-A4B vs 31B QAT — coding (L1-L5) + AgentWorldBench (RTX 4090)

## TL;DR

| Model | Coding | σ | Min/Max | 95% CI | TPS | AgentWorld | VRAM idle | GGUF | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| gemma4-26b-a4b-qat-q4 | 98.3 | 6.45 | 75/100 | [94.8, 101.9] | 120.3 | 38.6 | 19552 MB | — | WINNER: coding tied (98.3) at ~15x the TPS (120 vs 7.9); AgentWorld 38.6 over all 14 samples; 19.5 GB / 4.5 GB headroom. This host's primary opencode coding model. |
| gemma4-31b-qat-q4 | 98.3 | 6.45 | 75/100 | [94.8, 101.9] | 7.9 | 45.0 | 22836 MB | — | Coding tied (98.3) but ~15x slower (7.9 TPS); AgentWorld timed out on 9/14 samples (too slow for time-bounded tasks; 45.0 over a biased 5/14 subset, not comparable); 22.8 GB tight. No quality edge to justify the cost. |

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
| `gemma4-26b-a4b-qat-q4` | `unsloth/gemma-4-26B-A4B-it-qat-GGUF` | moe-26B-A4B | QAT UD-Q4_K_XL | — | GEMMA_CODING | 7110 |
| `gemma4-31b-qat-q4` | `unsloth/gemma-4-31B-it-qat-GGUF` | dense-31B | QAT UD-Q4_K_XL | — | GEMMA_CODING | 7111 |

## Coding suite (L1-L5)

Per-level pass counts (of N iterations) and mean score.

| Model | L1 | L2 | L3 | L4 | L5 | Score |
|---|---:|---:|---:|---:|---:|---:|
| gemma4-26b-a4b-qat-q4 | 15/15 | 15/15 | 14/15 | 15/15 | 15/15 | 98.3 |
| gemma4-31b-qat-q4 | 14/15 | 15/15 | 15/15 | 15/15 | 15/15 | 98.3 |

## AgentWorldBench (world-modeling)

Five-dimensional reference-grounded judge, 0-100 per domain.

| Model | MCP | SEARCH | TERMINAL | SWE | ANDROID | WEB | OS | Overall | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gemma4-26b-a4b-qat-q4 | 35.0 | 27.5 | 37.5 | 100.0 | 30.0 | 12.5 | 27.5 | 38.6 | 14/14 |
| gemma4-31b-qat-q4 | — | — | 45.0 | 57.5 | — | 20.0 | — | 45.0 | 5/14 |

### Judge dimensions (mean 1-5)

| Model | Format | Factuality | Consistency | Realism | Quality | Judge |
|---|---:|---:|---:|---:|---:|---|
| gemma4-26b-a4b-qat-q4 | 3.00 | 2.14 | 2.36 | 2.93 | 2.29 | opus |
| gemma4-31b-qat-q4 | 3.80 | 1.80 | 2.20 | 3.40 | 2.80 | opus |

## Recommendation

**Adopt `gemma4-26b-a4b-qat-q4` as this host's primary opencode coding model.**

The dense 31B was the "quality target" hypothesis — that full-param activation would
buy coding + world-modeling quality over the 4B-active 26B-A4B. The bench refutes it:

| Axis | 26B-A4B QAT | 31B QAT (dense) | Verdict |
|---|---:|---:|---|
| Coding score (15 iters) | 98.3 | 98.3 | **tied** |
| Coding TPS | 120.3 | 7.9 | **26B ~15x faster** |
| AgentWorld coverage | 14/14 | 5/14 (9 timed out) | **26B finishes; 31B too slow** |
| AgentWorld overall | 38.6 | 45.0 (biased 5/14) | not comparable |
| VRAM | 19.5 GB (4.5 GB headroom) | 22.8 GB (1.2 GB, tight) | **26B** |

Coding quality is **tied** (98.3 both, σ 6.45 both — the single L3 slip (26B) and L1
slip (31B) are temp-1.0 variance, not a model gap). The 31B's only "lead" is a 45.0
AgentWorld mean over a **biased 5/14 subset** — it timed out on 9/14 samples
(mcp/search/android/os all failed to generate within the 300 s budget at 7.9 TPS), so
that number is not comparable to the 26B's full 14/14. On every axis that matters for a
daily-driver coding model — speed, VRAM headroom, and the ability to finish time-bounded
agent tasks — the 26B-A4B QAT wins, with no quality cost.

**Decision:** wire `gemma4-26b-a4b-qat-q4` into `modes/code.yaml` (follow-up
`gpumod-unil`). The 31B stays the dense quality reference but is not the daily driver;
revisit only if a future build/link lifts its ~8 TPS enough to make time-bounded tasks
viable. The 31B's 128K context (this ticket's prep) is kept for the bench but leaves no
MTP headroom (`gpumod-gaf2` must use a lower context to re-add MTP).

## Methodology caveats

- **gemma4-31b-qat-q4** AgentWorldBench coverage 5/14 — 9 sample(s) dropped (oversized prompt exceeded context, or a gen/judge error). Comparisons are over scored samples only.
- 31B runs at 128K context (preset bumped 32K->128K in this ticket's prep) so it covers AgentWorld's largest web/os world-model prompts (~81K tokens); measured 22822 MiB / ~1.2 GB free, VRAM-stable (KV pre-allocated, flat curve — does NOT grow even on the ~81K prompts). TIGHT on a 24 GB card: clamav stopped + heavy apps closed for the run (ornith tight-35B precedent). Residual context asymmetry (26B 256K vs 31B 128K) is negligible for coverage — both exceed the max prompt.
- q8_0 KV buys nothing here (tested): 128K + q8_0 KV measured 22918 MiB — identical to f16 (the 17.3 GB weights dominate; Gemma's sliding-window attention keeps the KV small). The bare f16-KV recipe is kept (also avoids the preset's documented q8+FA decode-collapse warning). 128K leaves NO MTP headroom — 128K + MTP can't both fit 24 GB; gpumod-gaf2 must re-add MTP at a LOWER context, not on this preset.
- TPS is expected to favor the 26B heavily (4B-active MoE vs dense 31B on Gen1 x4); the meaningful axis is QUALITY (coding score + AgentWorld), not TPS. Interpret TPS against the 124 tok/s host ceiling (RCA: .notes/20260719-egpu-oculink-pcie-gen1-downtrain.md — fixed link, hardware not a preset deficiency). Both arms --reasoning on; runner normalizers extract from content, fall back to reasoning_content. Coding max_tokens=32768 + AgentWorld --gen-max-tokens 2048 (match the ornith baseline — change both arms or neither). AgentWorld judge = claude -p (opus), --sample 2 (7 domains x 2 samples x 2 models = 28 generations + judge calls; bounded + comparable to the baseline).
