# SMOKE RUN — Qwen3.8-27B UD-IQ3_XXS + MTP vs Gemma 4 12B QAT + MTP — coding (L1-L5) + AgentWorldBench (RTX 4060 Ti, 16 GB)

## TL;DR

| Model | Coding | σ | Min/Max | 95% CI | TPS | AgentWorld | VRAM idle | GGUF | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| gemma4-12b-qat-mtp-q4 | 100.0 | 0.00 | 100/100 | [100.0, 100.0] | 80.0 | 58.0 | 13632 MB | — | — |
| qwen38-27b-iq3xxs | 25.0 | 0.00 | 25/25 | [25.0, 25.0] | 37.2 | 20.0 | 14469 MB | — | — |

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
| GPU | NVIDIA GeForce RTX 4060 Ti, 16380 MiB |
| Host RAM | 31 GiB |
| llama.cpp | 9784 (8be759e6f) |
| Stability defaults | GGML_CUDA_NO_PINNED=1 (template default); preflight RAM/VRAM checks |

## Models tested

| Model | Source | Architecture | Quant | GGUF | Sampler | Port |
|---|---|---|---|---:|---|---:|
| `gemma4-12b-qat-mtp-q4` | `unsloth/gemma-4-12B-it-qat-GGUF` | dense-12B+mtp | QAT UD-Q4_K_XL | — | GEMMA_CODING | 7107 |
| `qwen38-27b-iq3xxs` | `unsloth/Qwen3.8-27B-GGUF` | dense-27B-hybrid-linear+mtp | UD-IQ3_XXS | — | THINKING_CODING | 7120 |

## Coding suite (L1-L5)

Per-level pass counts (of N iterations) and mean score.

| Model | L1 | L2 | L3 | L4 | L5 | Score |
|---|---:|---:|---:|---:|---:|---:|
| gemma4-12b-qat-mtp-q4 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 100.0 |
| qwen38-27b-iq3xxs | 0/1 | 0/1 | 1/1 | 0/1 | 0/1 | 25.0 |

## AgentWorldBench (world-modeling)

Five-dimensional reference-grounded judge, 0-100 per domain.

| Model | MCP | SEARCH | TERMINAL | SWE | ANDROID | WEB | OS | Overall | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gemma4-12b-qat-mtp-q4 | 50.0 | — | 45.0 | 100.0 | 75.0 | 20.0 | — | 58.0 | 5/7 |
| qwen38-27b-iq3xxs | — | 5.0 | 10.0 | — | 45.0 | — | — | 20.0 | 3/7 |

### Judge dimensions (mean 1-5)

| Model | Format | Factuality | Consistency | Realism | Quality | Judge |
|---|---:|---:|---:|---:|---:|---|
| gemma4-12b-qat-mtp-q4 | 4.20 | 2.60 | 3.20 | 3.80 | 2.80 | opus |
| qwen38-27b-iq3xxs | 2.33 | 1.33 | 2.00 | 2.00 | 1.33 | opus |

## Methodology caveats

- **gemma4-12b-qat-mtp-q4** AgentWorldBench coverage 5/7 — 2 sample(s) dropped (oversized prompt exceeded context, or a gen/judge error). Comparisons are over scored samples only.
- **qwen38-27b-iq3xxs** AgentWorldBench coverage 3/7 — 4 sample(s) dropped (oversized prompt exceeded context, or a gen/judge error). Comparisons are over scored samples only.
- **THE QWEN CODING SCORE IS A HARNESS ARTIFACT, NOT A MEASUREMENT (gpumod-p5lb).**
  `CodeAnswerNormalizer` returns `content` only when it contains a ``` fence; otherwise it
  prepends the whole reasoning trace and `extract_code` (first-fence-wins) grades a draft
  mined from the thinking. Qwen3.8 emits BARE, UNFENCED code, so 4 of 5 levels were graded
  on the wrong text: L1 on a 4-line usage example, L5 on a 4-line test snippet
  (`from solution import ...`), L2 on reasoning-prose concatenated with code (hence the
  reported "SyntaxError"). Only L3 — where the model happened to fence its answer — was
  graded on what it actually wrote, and it passed. Re-scoring the SAME saved responses
  against the SAME tests, extracting from `content` only, gives **75/75 on every level the
  model was allowed to finish** versus the 25/100 published above. Gemma fenced all 5 of its
  answers and was unaffected, so its 100/100 stands. This table therefore compares
  markdown-fence compliance, not coding ability, and the Qwen arm must be re-run after the
  fix. Note the artifacts DISAGREE with the scores: the saved `L*_code.py` files go through
  the unwrap path and show the correct code.
- **L4/L5 were truncated, not wrong (gpumod-dkvl).** Both ran out of budget inside the
  reasoning block — 71258 and 65701 chars of reasoning, both ending mid-sentence, with
  `content` EMPTY — and were published as ordinary zeros. The client never reads
  `finish_reason`, so a truncated generation is indistinguishable from a bad answer.
  The cap that bit was the REQUESTED budget, not the context window: `run_bench.sh`
  sets `MAXTOK=${MAXTOK:-16384}` and passes it as `--max-tokens`, and L4/L5 ran
  451 s and 442 s at the arm's 37.2 t/s mean — about 16.8k and 16.4k tokens, i.e.
  the 16384 cap. The ctx-24576 wall would have needed >51 t/s on those two slowest
  generations. So the model consumed its ENTIRE generation budget thinking and never
  reached an answer. (Separately latent, not this run's cause: `ModelSpec.max_tokens`
  defaults to 32768, so invoking the runner directly rather than through
  `run_bench.sh` would request more than a 24576-token window can hold.)
- **THIS IS A SMOKE RUN, NOT A RESULT.** 1 iteration and 1 AgentWorld sample per domain (the real run uses --iterations 3 --sample 4). Confidence intervals are meaningless at n=1; a single unlucky generation moves a level from 25 points to 0. Do not cite any number here as a finding.
- **CONFIG MISMATCH (gpumod-kdz5): the Qwen arm did NOT run the preset it is supposed to test.** `gpumod template install` writes the unit file but never ran `systemctl --user daemon-reload`, so systemd executed its cached copy. The revised preset (ctx 49152, vision removed, --n-gpu-layers 999, --fit off) was on disk and verified, but this run loaded mmproj and started at n_ctx 24576 — confirmed in the journal ('loaded multimodal model', 'new slot, n_ctx = 24576'). Every Qwen number below therefore describes a SUPERSEDED configuration.
- Consequence of that mismatch: the four AgentWorld domains that failed (mcp 44517, swe 41938, web 76987, os 80492 tokens) hit a 24576-token context limit that the revised preset already raises to 49152 — which covers mcp and swe. Only web/os are genuinely out of reach for a 27B on this card.
- The Qwen arm also ran with llama.cpp's `-fit` auto-fitter enabled, so its layer split was chosen by the fitter rather than pinned (gpumod-cq3p). It measured 14469 MiB of VRAM at 34-37 t/s — far better than the 7987 MiB / 2.07 t/s of the first attempt, but still not the pinned full-offload configuration under test.
- NOT iso-quant: UD-IQ3_XXS (~3-bit, 27B dense) vs QAT UD-Q4_K_XL (near-bf16, 12B dense). That asymmetry IS the research question, but a Qwen loss is not evidence about Qwen3.8 as a model — only about Qwen3.8 at ~3 bits on a 16 GB card.
- NOT iso-config: Gemma measures the live k3s pod operating point (--spec-draft-n-max 4, --parallel 2, --cont-batching, ctx 262144, --flash-attn on, q8_0 KV, --no-mmap, mmproj). That pod is configured outside gpumod.
- NOT iso-build: Qwen on host llama.cpp b9784 (8be759e6f); Gemma on the pod's own build b9994-14d3ba45f. The auto-detected Setup row probes ~/bin/llama-server and therefore reports ONLY the Qwen arm's build.
- NOT iso-sampler, by design: Qwen THINKING_CODING (temp 0.6) for cross-benchmark comparability with prior Qwen arms; Gemma GEMMA_CODING (temp 1.0 + rep-pen 1.05).
- The coding suite is SATURATED for Gemma 4 12B QAT (100/100 here and across 15 iterations on the 20260626 run), so it cannot show Qwen3.8 as better — only equal or worse. The intended separator is AgentWorldBench.
- Both TPS numbers are RTX 4060 Ti numbers. The Gemma 159.5 t/s from the 20260626 run is 4090-era and must NOT be carried over.
- Isolation asymmetry, deliberate: the Qwen arm had the card exclusively (Flux suspended, both GPU pods scaled to 0); the Gemma arm ran with the ASR pod resident. The run log also recorded ZFS-OVERLAP warnings — sanoid fires hourly on this host and a snapshot run overlapping GPU work is the documented trigger for its silent-freeze class.
