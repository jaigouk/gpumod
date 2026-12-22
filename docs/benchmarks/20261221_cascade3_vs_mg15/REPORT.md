# FINAL RUN: Nemotron-Labs Cascade-3 30B-A3B (IQ4_NL) vs Muse-Glimmer-1.5-30B — both served in-window: coding (L1-L5, 15 iters) + paired AgentWorldBench (eGPU host, 24 GB card, Gen1)

## TL;DR

| Model | Coding | σ | Min/Max | 95% CI | TPS | AgentWorld | VRAM idle | GGUF | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| mg15-q4xl-low | 100.0 | 0.00 | 100/100 | [100.0, 100.0] | 55.9 | 52.9 | 23140 MB | 14.6 GB | — |
| cascade3-30b-iq4nl | 50.3 | 49.15 | 0/100 | [23.2, 77.5] | 182.3 | 22.5 | 20090 MB | 17.6 GB | — |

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
| `cascade3-30b-iq4nl` | `PatriotOSS/Patriot-Nemotron-Cascade-3-30B-A3B-GGUF` | moe-hybrid-mamba2 | IQ4_NL | 17.6 GB | NEMOTRON_CASCADE | 7155 |

## Performance

Prefill = Σprompt tokens / Σprefill time; draft accept = Σaccepted / Σdrafted; max ctx = max(cached + prompt + generated) per coding level. AW throughputs are token-weighted (Σtokens / Σms) from raw server timings; older AgentWorld results without them fall back to the mean of per-request rates. Reasoning tokens are approximate on llama-server (re-tokenized text). — = not reported: legacy run, no drafter, or (coding Prefill t/s, gpumod-72a9) no cold-prefill sample — arms whose coding prompts were all KV-cache hits report — and prefill is read from the AW prompts column instead.

| Model | Prefill t/s | Draft accept | Median answer (s) | Max ctx | Median reasoning tok | AW prefill t/s | AW decode t/s | AW draft accept | AW median reasoning tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mg15-q4xl-low | — | — | 11.0 | 1464 | 213 | 2404.0 | 52.0 | — | 104 |
| cascade3-30b-iq4nl | 866.9 | — | 12.6 | 17103 | 2096 | 5359.7 | 169.5 | — | 544 |

## Coding suite (L1-L5)

Per-level pass counts (of N iterations) and mean score.

| Model | L1 | L2 | L3 | L4 | L5 | Score |
|---|---:|---:|---:|---:|---:|---:|
| mg15-q4xl-low | 15/15 | 15/15 | 15/15 | 15/15 | 15/15 | 100.0 |
| cascade3-30b-iq4nl | 8/15 | 7/15 | 8/15 | 8/15 | 6/15 | 50.3 |

## AgentWorldBench (world-modeling)

Five-dimensional reference-grounded judge, 0-100 per domain.

| Model | MCP | SEARCH | TERMINAL | SWE | ANDROID | WEB | OS | Overall | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mg15-q4xl-low | 50.0 | 27.5 | 50.0 | 60.0 | 72.5 | 27.5 | 82.5 | 52.9 | 14/14 |
| cascade3-30b-iq4nl | 25.0 | 10.0 | 10.0 | 20.0 | 30.0 | 7.5 | 55.0 | 22.5 | 14/14 |

### Judge dimensions (mean 1-5)

| Model | Format | Factuality | Consistency | Realism | Quality | Judge |
|---|---:|---:|---:|---:|---:|---|
| mg15-q4xl-low | 4.07 | 2.21 | 3.07 | 3.36 | 2.86 | opus |
| cascade3-30b-iq4nl | 2.36 | 1.50 | 2.14 | 1.79 | 1.71 | opus |

## Methodology caveats

- FINAL RUN (gpumod-fbx6), paired: both arms served in-window, 15 coding iterations (75 levels) each. Decision rule frozen in PREREG.md (committed before artifacts): ADOPT cascade3-30b-iq4nl iff F1 score(C3) >= score(MG) - 2.0 AND F2 >= 73/75 levels AND F3 AW(C3) >= AW(MG) - 10 AND F4 fit (ctx >= 131072, >= 1000 MiB free) AND F5 NIAH 3/3 at 262144 both arms; else KEEP mg15-q4xl-low-3x349k. Applied mechanically in verdict.md.
- Each arm runs its own sampler recipe via --sampler (MG muse_default = Meta defaults, effort low server-side; C3 nemotron_cascade = the card recipe, thinking ON). AgentWorld is protocol-sensitive; the 10-point F3 margin absorbs that mismatch (PREREG).
- Context and KV come from the presets: C3 262144 f16 KV (hybrid Mamba-2/MoE, 6 attn layers, muse-1.1.1 build); MG 1M pool q8_0 K/V over 3 x 349696 slots, text-only, effort low server-side; served ctx confirmed in isolation.log.
- One untimed warm-up request per arm runs before iteration 1; major faults are logged per arm in isolation.log.
