# Qwen4-35B-A3B retune screen vs qwen38-27b-pi-q4xl-mtp: coding (L1-L5, 5 iters) + AgentWorldBench (RTX 4090 eGPU, Gen1)

## TL;DR

| Model | Coding | σ | Min/Max | 95% CI | TPS | AgentWorld | VRAM idle | GGUF | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| qwen38-27b-pi-q4xl-mtp-nb | 97.0 | 6.71 | 85/100 | [88.7, 105.3] | 69.1 | 47.5 | 22958 MB | 16.4 GB | BASELINE · KEEP (24/25, futility stop) |
| qwen4-35b-a3b-iq4xs-low | 100.0 | 0.00 | 100/100 | [100.0, 100.0] | 105.6 | 37.1 | 22874 MB | 19.1 GB | NEAR MISS 25/25 · AW bar −0.36 |
| qwen4-35b-a3b-iq4xs-t06 | 93.0 | 10.95 | 75/100 | [79.4, 106.6] | 105.4 | 45.7 | 22874 MB | 19.1 GB | FAIL 23/25 |
| qwen4-35b-a3b-iq4xs-e8 | 93.0 | 10.95 | 75/100 | [79.4, 106.6] | 105.0 | 43.2 | 22874 MB | 19.1 GB | FAIL 23/25 |
| qwen4-35b-a3b-iq4nl-e8 | 98.0 | 4.47 | 90/100 | [92.4, 103.6] | 102.2 | 45.7 | 22852 MB | 20.1 GB | FAIL 24/25 |

## Verdict

**Verdict: KEEP `qwen38-27b-pi-q4xl-mtp` (Qwen3.8-27B + pi LoRA, thinking off) for the pi.dev coding agent — screen futility stop (stages C4/C5).**

| | pi (v1.1.1 twin) | -low (S1) | -t06 (S2) | -e8 (S3) | -iq4nl-e8 (S4) |
|---|---:|---:|---:|---:|---:|
| Coding (L1-L5, 5 iterations) | 97.0, 24/25 levels | **100.0, 25/25** | 93.0, 23/25 | 93.0, 23/25 | 98.0, 24/25 |
| PASS all coding (min 100, 25/25) | no | **yes** | no | no | no |
| Time to finished answer, coding (Tc) | **6.81 s** | 11.66 s (×1.7) | 20.14 s (×3.0) | 23.42 s (×3.4) | 21.74 s (×3.2) |
| Time to finished answer, AgentWorld (Ta) | 36.0 s | **17.0 s** | 25.6 s | 19.4 s | 21.4 s |
| AgentWorld score (n = 14, own `--sampler` protocol) | **47.5** | 37.1 | 45.7 | 43.2 | 45.7 |

Why KEEP pi:

- **The screen promotion rule is 25/25 levels AND E2 AND AgentWorld ≥ AW(pi) − 10 (bar 37.5). No challenger is promotion-eligible, so C5's final run is skipped** (the futility stop was pre-registered in stage C4; `screen/promotion.json` re-checks it with the screen-promotion checker).
- **S1 (`-low`) is the near miss.** It is the only arm with a perfect 25/25 coding screen and the fastest Qwen4 arm on both Tc and Ta. It misses the AgentWorld bar by 0.36 points — on 14 samples, about one judge point on one sample. The rule and bar were pre-registered, so this page does not move them after the fact.
- **S2, S3 and S4 fail on coding** (23–24 of 25 levels; failures in the README). Under the q545 E1 rule (AW ≥ pi's 47.5) every challenger fails too; under E2 all four arms hold (≥ 131072 ctx, needles found, ≥ 1000 MiB free).
- **AgentWorld is protocol-sensitive.** pi scores 47.5 under its own `non_thinking` recipe and 57.5 under q545's single-temperature `--gen-temp 0.6` protocol, so the 10-point bar is drawn against the deciding protocol (each arm's own `--sampler`). C6b re-decides under the stamped `--sampler` protocol.

What Qwen4 does offer: 30% more context (212992 vs 163840 tokens) in the same VRAM, 42–50% faster decode, and AgentWorld answers 26–53% sooner. None of the screened recipes beats pi on accuracy, and only `-low` comes close.

1. **Known grader artefact.** pi's screen miss (it4 L4) graded an abandoned 2612-char draft fence (1/2) instead of the final 684-char answer (2/2); pi was really 25/25. The same artefact affects the 2026-12-04 screen's pi it9 L4. The fence-v2 rule fixes extraction; stored results are not re-scored in place — the erratum is tracked separately. This does not change the verdict: pi still holds the baseline AW score, and every challenger still fails on its own numbers.
2. **This is the screen report, not the final run.** 5 iterations per arm (25 levels): one failed level moves an arm from eligible to not eligible. Stage C6b re-runs 15 iterations under the `quality-first-v1` decision rule (non-inferiority margins, paired AgentWorld, Holm correction) and generates the dedicated final report.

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
| NVIDIA driver | 580.159.03 (open kernel modules; loaded for the whole run window) |
| Host RAM | 29 GiB |
| Stability defaults | GGML_CUDA_NO_PINNED=1 (template default); preflight RAM/VRAM checks |
| llama.cpp | v1.1.1 (~/bin/llama.cpp-v1.1.1, commit 1579b02, includes PR #33626) |

## Models tested

| Model | Source | Architecture | Quant | GGUF | Sampler | Port |
|---|---|---|---|---:|---|---:|
| `qwen38-27b-pi-q4xl-mtp-nb` | `unsloth/Qwen3.8-27B-GGUF` | dense-27B+mtp+lora | UD-Q4_K_XL | 16.4 GB | NON_THINKING | 7128 |
| `qwen4-35b-a3b-iq4xs-low` | `unsloth/Qwen4-35B-A3B-GGUF` | moe-35B-A3B+engram | UD-IQ4_XS | 19.1 GB | QWEN4_THINKING | 7131 |
| `qwen4-35b-a3b-iq4xs-t06` | `unsloth/Qwen4-35B-A3B-GGUF` | moe-35B-A3B+engram | UD-IQ4_XS | 19.1 GB | THINKING_CODING | 7126 |
| `qwen4-35b-a3b-iq4xs-e8` | `unsloth/Qwen4-35B-A3B-GGUF` | moe-35B-A3B+engram-q8 | UD-IQ4_XS + engram Q8_0 | 19.1 GB | QWEN4_THINKING | 7132 |
| `qwen4-35b-a3b-iq4nl-e8` | `unsloth/Qwen4-35B-A3B-GGUF` | moe-35B-A3B+engram-q8 | UD-IQ4_NL + engram Q8_0 | 20.1 GB | QWEN4_THINKING | 7133 |

## Performance

Prefill = Σprompt tokens / Σprefill time; draft accept = Σaccepted / Σdrafted; max ctx = max(cached + prompt + generated) per coding level. AW throughputs are token-weighted (Σtokens / Σms) from raw server timings; older AgentWorld results without them fall back to the mean of per-request rates. Reasoning tokens are approximate on llama-server (re-tokenized text). — = not reported (legacy run or no drafter).

| Model | Prefill t/s | Draft accept | Median answer (s) | Max ctx | Median reasoning tok | AW prefill t/s | AW decode t/s | AW draft accept | AW median reasoning tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen38-27b-pi-q4xl-mtp-nb | 75.0 | 87.1% | 4.9 | 1426 | — | 1316.4 | 57.1 | 96.5% | — |
| qwen4-35b-a3b-iq4xs-low | 335.7 | — | 11.4 | 2767 | 222 | 4610.8 | 86.3 | — | 24 |
| qwen4-35b-a3b-iq4xs-t06 | 421.8 | — | 17.4 | 4008 | 834 | 4653.3 | 91.3 | — | 108 |
| qwen4-35b-a3b-iq4xs-e8 | 405.4 | — | 20.5 | 7738 | 1051 | 4583.9 | 88.8 | — | 62 |
| qwen4-35b-a3b-iq4nl-e8 | 394.2 | — | 19.7 | 4173 | 657 | 4648.2 | 86.8 | — | 124 |

## Coding suite (L1-L5)

Per-level pass counts (of N iterations) and mean score.

| Model | L1 | L2 | L3 | L4 | L5 | Score |
|---|---:|---:|---:|---:|---:|---:|
| qwen38-27b-pi-q4xl-mtp-nb | 5/5 | 5/5 | 5/5 | 4/5 | 5/5 | 97.0 |
| qwen4-35b-a3b-iq4xs-low | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 100.0 |
| qwen4-35b-a3b-iq4xs-t06 | 5/5 | 5/5 | 4/5 | 5/5 | 4/5 | 93.0 |
| qwen4-35b-a3b-iq4xs-e8 | 4/5 | 5/5 | 5/5 | 5/5 | 4/5 | 93.0 |
| qwen4-35b-a3b-iq4nl-e8 | 5/5 | 5/5 | 5/5 | 5/5 | 4/5 | 98.0 |

## AgentWorldBench (world-modeling)

Five-dimensional reference-grounded judge, 0-100 per domain.

| Model | MCP | SEARCH | TERMINAL | SWE | ANDROID | WEB | OS | Overall | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen38-27b-pi-q4xl-mtp-nb | 30.0 | 17.5 | 42.5 | 50.0 | 75.0 | 32.5 | 85.0 | 47.5 | 14/14 |
| qwen4-35b-a3b-iq4xs-low | 45.0 | 10.0 | 35.0 | 2.5 | 45.0 | 27.5 | 95.0 | 37.1 | 14/14 |
| qwen4-35b-a3b-iq4xs-t06 | 50.0 | 12.5 | 27.5 | 32.5 | 67.5 | 35.0 | 95.0 | 45.7 | 14/14 |
| qwen4-35b-a3b-iq4xs-e8 | 45.0 | 20.0 | 22.5 | 7.5 | 72.5 | 40.0 | 95.0 | 43.2 | 14/14 |
| qwen4-35b-a3b-iq4nl-e8 | 40.0 | 22.5 | 12.5 | 52.5 | 67.5 | 30.0 | 95.0 | 45.7 | 14/14 |

### Judge dimensions (mean 1-5)

| Model | Format | Factuality | Consistency | Realism | Quality | Judge |
|---|---:|---:|---:|---:|---:|---|
| qwen38-27b-pi-q4xl-mtp-nb | 3.57 | 2.29 | 2.86 | 3.14 | 2.64 | opus |
| qwen4-35b-a3b-iq4xs-low | 3.29 | 1.86 | 2.43 | 2.71 | 2.14 | opus |
| qwen4-35b-a3b-iq4xs-t06 | 3.57 | 2.00 | 2.93 | 3.21 | 2.43 | opus |
| qwen4-35b-a3b-iq4xs-e8 | 3.71 | 1.93 | 2.71 | 2.93 | 2.36 | opus |
| qwen4-35b-a3b-iq4nl-e8 | 3.43 | 2.14 | 2.93 | 3.14 | 2.50 | opus |

## Methodology caveats

- SCREEN, not the final run: 5 coding iterations per arm (25 levels). Promotion rule: 25/25 levels AND E2 AND AgentWorld >= AW(pi) - 10 (promotion.json, gpumod.benchmarks.screen_promotion); the final ADOPT/KEEP rule is applied by C5 (verdict.py).
- All arms on llama.cpp v1.1.1. The pi arm is qwen38-27b-pi-q4xl-mtp-nb, a twin of the production pick that differs only in build/port/alias; thinking OFF.
- AgentWorld runs the deciding protocol only: each arm's own sampler recipe via --sampler (pi-nb non_thinking; -t06 thinking_coding, i.e. temp 0.6; -low/-e8 qwen4_thinking, temp 1.0). --gen-max-tokens 32768. The q545 --gen-temp 0.6 protocol is C5's secondary run.
- Context and KV come from the presets: Qwen4 arms 212992 q8_0 K/V (-iq4nl-e8: 147456), no MTP, FA auto (smoke/ladder.md adopted rows); pi 163840 q4_0 K/V + MTP n2 (its preset, qwen38-27b-pi-q4xl-mtp-nb.yaml).
- -low sets reasoning_effort low server-side; -e8 arms map the Q8_0 engram via --ple (lazy CPU mmap). One untimed warm-up request per arm runs before iteration 1; major faults are logged per arm in isolation.log.
