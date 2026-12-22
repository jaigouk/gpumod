# FINAL RUN: Muse-Glimmer-1.5-30B GSQ-RCO IQ3_XXS vs UD-Q4_K_XL — quant-only paired comparison, both served in-window at 349696/slot: coding (L1-L5, 15 iters) + paired AgentWorldBench (eGPU host, 24 GB card, Gen1)

## TL;DR

| Model | Coding | σ | Min/Max | 95% CI | TPS | AgentWorld | VRAM idle | GGUF | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| mg15-q4xl-low | 100.0 | 0.00 | 100/100 | [100.0, 100.0] | 55.8 | 56.8 | 23140 MB | 14.6 GB | — |
| mg15-gsq-rco-iq3xxs | 100.0 | 0.00 | 100/100 | [100.0, 100.0] | 74.2 | 59.3 | 18656 MB | 11.8 GB | — |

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
| `mg15-q4xl-low` | `unsloth/Muse-Glimmer-1.5-30B-GGUF` | dense-30B+swa | UD-Q4_K_XL | 14.6 GB | MUSE_DEFAULT | 7146 |
| `mg15-gsq-rco-iq3xxs` | `ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF` | dense-30B+swa | IQ3_XXS | 11.8 GB | MUSE_DEFAULT | 7157 |

## Performance

Prefill = Σprompt tokens / Σprefill time; draft accept = Σaccepted / Σdrafted; max ctx = max(cached + prompt + generated) per coding level. AW throughputs are token-weighted (Σtokens / Σms) from raw server timings; older AgentWorld results without them fall back to the mean of per-request rates. Reasoning tokens are approximate on llama-server (re-tokenized text). — = not reported: legacy run, no drafter, or (coding Prefill t/s, gpumod-72a9) no cold-prefill sample — arms whose coding prompts were all KV-cache hits report — and prefill is read from the AW prompts column instead.

| Model | Prefill t/s | Draft accept | Median answer (s) | Max ctx | Median reasoning tok | AW prefill t/s | AW decode t/s | AW draft accept | AW median reasoning tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mg15-q4xl-low | — | — | 10.1 | 1457 | 220 | 2397.4 | 51.9 | — | 102 |
| mg15-gsq-rco-iq3xxs | — | — | 7.5 | 1601 | 209 | 2154.3 | 67.4 | — | 88 |

## Coding suite (L1-L5)

Per-level pass counts (of N iterations) and mean score.

| Model | L1 | L2 | L3 | L4 | L5 | Score |
|---|---:|---:|---:|---:|---:|---:|
| mg15-q4xl-low | 15/15 | 15/15 | 15/15 | 15/15 | 15/15 | 100.0 |
| mg15-gsq-rco-iq3xxs | 15/15 | 15/15 | 15/15 | 15/15 | 15/15 | 100.0 |

## AgentWorldBench (world-modeling)

Five-dimensional reference-grounded judge, 0-100 per domain.

| Model | MCP | SEARCH | TERMINAL | SWE | ANDROID | WEB | OS | Overall | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mg15-q4xl-low | 50.0 | 30.0 | 45.0 | 57.5 | 87.5 | 32.5 | 95.0 | 56.8 | 14/14 |
| mg15-gsq-rco-iq3xxs | 50.0 | 37.5 | 70.0 | 60.0 | 75.0 | 30.0 | 92.5 | 59.3 | 14/14 |

### Judge dimensions (mean 1-5)

| Model | Format | Factuality | Consistency | Realism | Quality | Judge |
|---|---:|---:|---:|---:|---:|---|
| mg15-q4xl-low | 3.93 | 2.50 | 3.36 | 3.50 | 3.07 | opus |
| mg15-gsq-rco-iq3xxs | 4.14 | 2.71 | 3.36 | 3.64 | 3.00 | opus |

## Methodology caveats

- FINAL RUN (gpumod-4eip), paired quant-only comparison: same base model, same engine build (muse-1.1.1), same sampler recipe (muse_default), same effort low, same 349696/slot serving shape; the only variable is the weights quant (UD-Q4_K_XL vs GSQ-RCO IQ3_XXS). Decision rule frozen in PREREG.md (committed before artifacts): ADOPT mg15-gsq-rco-iq3xxs iff F1 score(GSQ) >= score(MG) - 2.0 AND F2 >= 73/75 levels AND F3 AW(GSQ) >= AW(MG) - 10 AND F4 fit (rung >= 262144/slot, >= 1000 MiB free, 3-concurrent OK) AND F5 NIAH 3/3 at 349696 both arms; else KEEP mg15-q4xl-low-3x349k. Applied mechanically in verdict.md.
- Candidate quant is card-reported 99.7% task-average recovery vs BF16 at effort xhigh; this window measures effort low on both arms (the incumbent's production setting). No re-rolls; sampler/effort changes need a NEW PREREG.
- Context and KV come from the presets: both arms 1M pool q8_0 K/V over 3 x 349696 slots, text-only; candidate weights 9.94 GB on GPU + 2.69 GB BF16 token embedding in system RAM (G2-measured mmap_overhead_factor 0.88); served ctx confirmed in isolation.log.
- One untimed warm-up request per arm runs before iteration 1; major faults are logged per arm in isolation.log. G2 smoke observed concurrent-decode collapse at 524k x 3 (0.4-1.0 t/s each); at the parity rung parallel needles completed correctly (3/3).
