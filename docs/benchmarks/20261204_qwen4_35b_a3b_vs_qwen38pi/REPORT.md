# Qwen4-35B-A3B vs qwen38-27b-pi-q4xl-mtp — coding (L1-L5) + AgentWorldBench (RTX 4090 eGPU, Gen1)

## TL;DR

| Model | Coding | σ | Min/Max | 95% CI | TPS | AgentWorld | VRAM idle | GGUF | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| qwen38-27b-pi-q4xl-mtp-nb | 99.0 | 3.87 | 85/100 | [96.9, 101.1] | 70.0 | 57.5 | 22960 MB | 16.4 GB | BASELINE · KEEP (74/75, Tc 6.2 s) |
| qwen4-35b-a3b-iq4xs-nothink | 92.7 | 11.32 | 75/100 | [86.4, 98.9] | 99.7 | 45.4 | 22878 MB | 19.1 GB | FAIL 70/75 · Tc tie (−4.8%) |
| qwen4-35b-a3b-iq4xs | 97.0 | 9.22 | 65/100 | [91.9, 102.1] | 105.3 | 38.6 | 22878 MB | 19.1 GB | FAIL 72/75 (re-scored) · Tc ×4.0 |

## Verdict

**Verdict: KEEP `qwen38-27b-pi-q4xl-mtp` (Qwen3.8-27B + pi LoRA, thinking off) for the pi.dev coding agent.**

| | pi (v1.1.1 twin) | Qwen4 non-thinking | Qwen4 thinking |
|---|---:|---:|---:|
| Coding (L1-L5, 15 iterations) | **99.0**, 74/75 levels | 92.7, 70/75 | 97.0, 72/75¹ |
| PASS all coding (min 100, 75/75) | no | no | no |
| Time to finished answer, coding (Tc) | 6.24 s | **5.94 s** (−4.8%) | 25.02 s (×4.0) |
| Time to finished answer, AgentWorld (Ta) | 37.3 s | **21.5 s** (−42%) | 24.1 s (−35%) |
| AgentWorld score (n = 14, 95% CI) | **57.5** [40.0, 75.0] | 45.4 [29.2, 61.5] | 38.6 [23.4, 53.7] |
| Decode (coding) | 70.0 t/s | 99.7 t/s | **105.3 t/s** |
| Context / VRAM peak | 163840 / 22968 MiB | **212992** / 22896 MiB | **212992** / 22896 MiB |

Why KEEP pi:

- **No arm passes, so rule 1 applies: neither passes → KEEP pi.** The rule needs every one of the 75 coding levels to pass. pi misses one (L4, iteration 9: a thread-safety test, `assert 0 > 0`). Both Qwen4 arms miss more, and those misses are real model errors.
- **The verdict does not depend on pi's miss.** Even if pi had passed, rule 2 (exactly one passes → that one wins) would still pick pi. Even ignoring PASS, the non-thinking arm's coding time is a tie: 4.8% faster, inside the ±5% band where the incumbent stays. The thinking arm is 4× slower on coding.
- **Qwen4 is faster but less correct.** It decodes 42–50% faster and answers AgentWorld samples 35–42% sooner. But it scores lower on coding: the non-thinking arm returns errors where the spec says to return `None` (L1, 4 times). It also scores 12–19 points lower on AgentWorld, with factuality 1.7–1.9 against pi's 2.6. The thinking arm's AgentWorld CI upper bound (53.7) is below pi's mean.

What Qwen4 does offer: 30% more context (212992 vs 163840 tokens) in the same VRAM, and the fastest decode on the card. That is not enough to trade correctness for, in a coding agent.

1. Re-scored after a grader fix. As first graded, the arm scored 92.0 with 67/75 levels: five of its L4 levels (iterations 1, 3, 4, 5, 15) failed because the extractor graded a short snippet quoting the bug instead of the full fix that came after it. The fixed extractor grades the longest python fence that parses; the result JSONs were re-scored in place (5 fail→pass, 0 pass→fail). Re-scored, the arm scores 97.0 [91.9, 102.1] with 72/75 levels and a minimum of 65. That is still a FAIL, and the verdict does not change. The table and REPORT.md show the re-scored grades.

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
| `qwen4-35b-a3b-iq4xs-nothink` | `unsloth/Qwen4-35B-A3B-GGUF` | moe-35B-A3B+engram | UD-IQ4_XS | 19.1 GB | NON_THINKING | 7127 |
| `qwen4-35b-a3b-iq4xs` | `unsloth/Qwen4-35B-A3B-GGUF` | moe-35B-A3B+engram | UD-IQ4_XS | 19.1 GB | QWEN4_THINKING | 7126 |

## Performance

Prefill = Σprompt tokens / Σprefill time; draft accept = Σaccepted / Σdrafted; max ctx = max(cached + prompt + generated) per coding level. AW throughputs are token-weighted (Σtokens / Σms) from raw server timings; older AgentWorld results without them fall back to the mean of per-request rates. Reasoning tokens are approximate on llama-server (re-tokenized text). — = not reported (legacy run or no drafter).

| Model | Prefill t/s | Draft accept | Median answer (s) | Max ctx | Median reasoning tok | AW prefill t/s | AW decode t/s | AW draft accept | AW median reasoning tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen38-27b-pi-q4xl-mtp-nb | 31.0 | 88.8% | 5.2 | 978 | — | 1322.7 | 61.4 | 97.7% | — |
| qwen4-35b-a3b-iq4xs-nothink | 134.4 | — | 5.3 | 1592 | — | 4676.9 | 86.0 | — | — |
| qwen4-35b-a3b-iq4xs | 408.6 | — | 20.7 | 10601 | 932 | 4631.0 | 90.7 | — | 211 |

## Coding suite (L1-L5)

Per-level pass counts (of N iterations) and mean score.

| Model | L1 | L2 | L3 | L4 | L5 | Score |
|---|---:|---:|---:|---:|---:|---:|
| qwen38-27b-pi-q4xl-mtp-nb | 15/15 | 15/15 | 15/15 | 14/15 | 15/15 | 99.0 |
| qwen4-35b-a3b-iq4xs-nothink | 11/15 | 15/15 | 15/15 | 15/15 | 14/15 | 92.7 |
| qwen4-35b-a3b-iq4xs | 15/15 | 15/15 | 14/15 | 15/15 | 13/15 | 97.0 |

## AgentWorldBench (world-modeling)

Five-dimensional reference-grounded judge, 0-100 per domain.

| Model | MCP | SEARCH | TERMINAL | SWE | ANDROID | WEB | OS | Overall | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen38-27b-pi-q4xl-mtp-nb | 50.0 | 32.5 | 47.5 | 62.5 | 87.5 | 27.5 | 95.0 | 57.5 | 14/14 |
| qwen4-35b-a3b-iq4xs-nothink | 45.0 | 20.0 | 35.0 | 25.0 | 65.0 | 32.5 | 95.0 | 45.4 | 14/14 |
| qwen4-35b-a3b-iq4xs | 35.0 | 17.5 | 30.0 | 22.5 | 40.0 | 30.0 | 95.0 | 38.6 | 14/14 |

### Judge dimensions (mean 1-5)

| Model | Format | Factuality | Consistency | Realism | Quality | Judge |
|---|---:|---:|---:|---:|---:|---|
| qwen38-27b-pi-q4xl-mtp-nb | 4.00 | 2.57 | 3.29 | 3.57 | 3.07 | opus |
| qwen4-35b-a3b-iq4xs-nothink | 3.57 | 1.93 | 2.93 | 3.14 | 2.50 | opus |
| qwen4-35b-a3b-iq4xs | 3.57 | 1.71 | 2.64 | 2.79 | 2.00 | opus |

## Methodology caveats

- All arms on llama.cpp v1.1.1. The pi arm is qwen38-27b-pi-q4xl-mtp-nb, a twin of the production pi pick that differs only in build/port/alias; the smoke measured no build delta (62.2 vs 62.1 t/s).
- qwen38-27b-pi-q4xl-mtp-nb and qwen4-35b-a3b-iq4xs-nothink run with thinking OFF; qwen4-35b-a3b-iq4xs runs thinking ON. Compared on time-to-finished-answer (decision rule in README.md).
- Context and KV differ: Qwen4 212992 q8_0 K/V, no MTP, FA auto; pi 163840 q4_0 K/V + MTP n2, FA on (q545.2 ladder).
- Qwen4 engram (shard 2, 11 GB) is a lazy CPU mmap read from SSD; one untimed warm-up request per arm runs before iteration 1. Major faults are logged per arm in isolation.log.
- AgentWorld --gen-temp 0.6 for every arm (overrides the Qwen4 recipe temp 1.0 / 0.7); -nothink also has server-side presence-penalty 1.5. --gen-max-tokens 32768, comparable only with the 2026-12-03 screen.
- qwen4-35b-a3b-iq4xs coding is re-scored after a grader fix: 5 L4 levels (iterations 1, 3, 4, 5, 15) first failed because extract_code graded the first python fence, a short snippet quoting the bug, not the full fix that follows. The fixed extractor grades the longest fence that parses (5 fail→pass, 0 pass→fail): 92.0 → 97.0 [91.9, 102.1], 72/75 levels, min 65, still not PASS. Every remaining failure is real (README.md).
- Decision metrics are means (README.md): Tc = mean coding-level duration (6.24 / 5.94 / 25.02 s), Ta = mean AgentWorld gen_seconds (37.3 / 21.5 / 24.1 s). The Performance table's 'Median answer' is a median and differs.
- '—' in the Performance table: Draft accept is empty for the Qwen4 arms because they run no drafter (MTP costs ~1.4 GB VRAM; q545.2 ladder). Reasoning tok is empty for pi-nb and -nothink because thinking is off (no reasoning_content).
