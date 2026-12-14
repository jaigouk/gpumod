# Ornith-1.0 vs Gemma 4 — coding (L1-L5) + AgentWorldBench (RTX 4090, llama.cpp b9784)

## TL;DR

| Model | Coding | σ | Min/Max | 95% CI | TPS | AgentWorld | VRAM idle | GGUF | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ornith1-9b-q8 | 88.0 | 11.62 | 75/100 | [81.6, 94.4] | 90.6 | 22.9 | 12887 MB | 8.9 GB | Trails both Gemma arms on coding (88) & world-modeling (22.9); slowest (no MTP). Not a daily-driver upgrade. |
| ornith1-35b-q4km | 90.0 | 12.68 | 75/100 | [83.0, 97.0] | 183.8 | 24.2 | 21387 MB | 19.7 GB | L2-L5 coding perfect but L1 runaways drag it to 90; agents VRAM-capped (n=12). No edge over Gemma 26B. |
| gemma4-12b-qat-mtp-q4 | 100.0 | 0.00 | 100/100 | [100.0, 100.0] | 159.5 | 25.0 | 9523 MB | 6.3 GB | Best value: perfect coding (100) at 9.5 GB / 159 TPS — validated for hermes-vibe-2x. |
| gemma4-26b-a4b-qat-mtp-q4 | 99.3 | 2.58 | 90/100 | [97.9, 100.8] | 233.2 | 31.1 | 21323 MB | 13.3 GB | Daily-driver baseline: best world-modeling (31.1) and fastest (233 TPS). |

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
| Host RAM | 31 GiB |
| llama.cpp | 9784 (8be759e6f) |
| Stability defaults | GGML_CUDA_NO_PINNED=1 (template default); preflight RAM/VRAM checks |

## Models tested

| Model | Source | Architecture | Quant | GGUF | Sampler | Port |
|---|---|---|---|---:|---|---:|
| `ornith1-9b-q8` | `deepreinforce-ai/Ornith-1.0-9B-GGUF` | dense-9B | Q8_0 | 8.9 GB | ORNITH_CODING | 7116 |
| `ornith1-35b-q4km` | `deepreinforce-ai/Ornith-1.0-35B-GGUF` | moe-35B-A3B | Q4_K_M | 19.7 GB | ORNITH_CODING | 7117 |
| `gemma4-12b-qat-mtp-q4` | `unsloth/gemma-4-12B-it-qat-GGUF` | dense-12B+mtp | QAT UD-Q4_K_XL | 6.3 GB | GEMMA_CODING | 7107 |
| `gemma4-26b-a4b-qat-mtp-q4` | `unsloth/gemma-4-26B-A4B-it-qat-GGUF` | moe-26B-A4B+mtp | QAT UD-Q4_K_XL | 13.3 GB | GEMMA_CODING | 7110 |

## Coding suite (L1-L5)

Per-level pass counts (of N iterations) and mean score.

| Model | L1 | L2 | L3 | L4 | L5 | Score |
|---|---:|---:|---:|---:|---:|---:|
| ornith1-9b-q8 | 14/15 | 12/15 | 13/15 | 15/15 | 12/15 | 88.0 |
| ornith1-35b-q4km | 9/15 | 15/15 | 15/15 | 15/15 | 15/15 | 90.0 |
| gemma4-12b-qat-mtp-q4 | 15/15 | 15/15 | 15/15 | 15/15 | 15/15 | 100.0 |
| gemma4-26b-a4b-qat-mtp-q4 | 15/15 | 15/15 | 15/15 | 15/15 | 14/15 | 99.3 |

> **Erratum (gpumod-ckpk, fence-v2, 2026-12-12):** `ornith1-9b-q8/iter_05/L5` was graded on an
> earlier draft fence. The fence-v2 rule (last self-contained answer fence, gpumod-n40t.4) grades
> the final answer, which passes. Under fence-v2: L5 12/15 → 13/15. Under the current grader other
> levels of this arm may also differ, so no arm total is restated here. Stored results are
> not re-scored: `result_ornith1-9b-q8.json`, the artifacts and every number on this page are as
> first graded. Verdict unchanged: ornith1-9b-q8 still trails both Gemma arms on coding and
> world-modeling and is not a daily-driver upgrade.
>
> **Erratum (gpumod-z7pb, 2026-12-14):** The "L1 runaways" attribution above for
> `ornith1-35b-q4km` was a grader artifact, not generation runaways. 5 of the 6 L1 failures
> (iter_01, 02, 11, 12, 14) are grader-fix rows (gpumod-a7v7: the first fence of the reasoning
> was a draft). Corrected under the current grader: ornith1-35b-q4km L1 9/15 → 14/15, coding
> mean 90.0 → 98.3; ornith1-9b-q8 coding mean 88.0 → 89.7 (iter_11 L1 also passes). Stored
> results are not re-scored; the table above keeps the as-first-graded numbers. Verdict
> unchanged: ornith1-35b-q4km still has no edge over Gemma 26B (99.3).

## AgentWorldBench (world-modeling)

Five-dimensional reference-grounded judge, 0-100 per domain.

| Model | MCP | SEARCH | TERMINAL | SWE | ANDROID | WEB | OS | Overall | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ornith1-9b-q8 | 27.5 | 20.0 | 17.5 | 5.0 | 30.0 | 22.5 | 37.5 | 22.9 | 14/14 |
| ornith1-35b-q4km | 27.5 | 37.5 | 40.0 | 15.0 | 15.0 | 10.0 | 10.0 | 24.2 | 12/14 |
| gemma4-12b-qat-mtp-q4 | 42.5 | 17.5 | 25.0 | 52.5 | 0.0 | 17.5 | 20.0 | 25.0 | 14/14 |
| gemma4-26b-a4b-qat-mtp-q4 | 22.5 | 12.5 | 42.5 | 100.0 | 10.0 | 17.5 | 12.5 | 31.1 | 14/14 |

### Judge dimensions (mean 1-5)

| Model | Format | Factuality | Consistency | Realism | Quality | Judge |
|---|---:|---:|---:|---:|---:|---|
| ornith1-9b-q8 | 2.36 | 1.50 | 1.93 | 2.29 | 1.50 | opus |
| ornith1-35b-q4km | 2.25 | 1.67 | 2.08 | 2.17 | 1.67 | opus |
| gemma4-12b-qat-mtp-q4 | 2.43 | 1.57 | 2.00 | 2.36 | 1.64 | opus |
| gemma4-26b-a4b-qat-mtp-q4 | 2.86 | 1.71 | 2.00 | 2.57 | 2.07 | opus |

## Methodology caveats

- **ornith1-35b-q4km** AgentWorldBench coverage 12/14 — 2 sample(s) dropped (oversized prompt exceeded context, or a gen/judge error). Comparisons are over scored samples only.
- Both Ornith arms route reasoning to the API reasoning_content field (card: <think>...</think> surfaced via the qwen3 reasoning parser); runner normalizers extract from content and fall back to reasoning_content. Ornith sampler = card values (temp 0.6/top_p 0.95/top_k 20) PLUS repetition_penalty=1.05 (card omits it) to break a degeneration loop seen in the 9B coding run; matches the gemma baseline's loop protection. BUDGET CAVEAT: the Ornith card recommends max_tokens 512-2048; the coding arm runs at 32768 (to match the reused gemma baseline + allow single-shot codegen), 16x the card max — the rep-penalty mitigates the extra rambling room. AgentWorldBench uses gen-max-tokens 2048 (within card spec). 35B ran at 64K ctx (VRAM ceiling) so its AgentWorldBench coverage is below the 9B (131072) — the 9B is the iso-context agentworld comparison. Gemma 4 12B QAT UD-Q4_K_XL + MTP (gemma4-12b-qat-mtp-q4, GEMMA_CODING sampler) benchmarked as the hermes-vibe-2x candidate model — QAT near-bf16 quality at 4-bit + MTP speculative decoding (quality-neutral, faster); MTP boosts its TPS vs the non-speculative arms. Both gemma arms reused/run on the same b9784 build (26B baseline reused from 20260625_unified, ~1-day-old; TPS carries a small host-load caveat). Judge = Claude via 'claude -p' (opus).
- 35B AgentWorldBench n=12, NOT 14: 2 of 14 samples failed to generate because the prompt exceeded the model's context — the largest web + os world-model prompts (~81K tokens) do not fit the 35B's 64K window (GEN ERROR), so they were dropped. The 9B (131072 ctx) scored all 14. Because the dropped samples are the two highest-context domains, the 35B AgentWorldBench mean is over its easier/shorter prompts only and is biased upward — it is NOT directly comparable to the 9B/gemma n=14 means. Raising the 35B context to cover these would exceed this host's VRAM freeze floor; the proper fix is a higher-VRAM GPU or a smaller-context AgentWorldBench subset.
- 35B coding L1 runaways: ornith1-35b-q4km passes L2-L5 perfectly (15/15 each) but only 9/15 on L1 (Basic Queue, the SIMPLEST task). The failures are generation runaways — despite repetition_penalty 1.05 the 35B occasionally rambles to the 32768 max_tokens cap and emits no extractable code. So its 90.0 coding mean is dragged down by an L1 stability/verbosity issue on short prompts, NOT a coding-ability gap (L2-L5 = 100). rep_pen 1.05 reduced the runaways (the unprotected first run looped on nearly every L1) but did not eliminate them on the 35B; the 9B at the same sampler is clean (L1 14/15).
