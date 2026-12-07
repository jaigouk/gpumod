# Qwen4-35B-A3B GSQ-RCO IQ3_XXS screen vs qwen38-27b-pi-q4xl-mtp: coding (L1-L5, 5 iters) + AgentWorldBench (RTX 4090 eGPU, Gen1)

## TL;DR

| Model | Coding | σ | Min/Max | 95% CI | TPS | AgentWorld | VRAM idle | GGUF | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| qwen38-27b-pi-q4xl-mtp-nb | 97.0 | 6.71 | 85/100 | [88.7, 105.3] | 69.0 | **58.9** | 22952 MB | 16.4 GB | BASELINE · KEEP (24/25, futility stop) |
| qwen4-35b-gsq-iq3xxs | 95.0 | 11.18 | 75/100 | [81.1, 108.9] | 106.3 | 46.4 | 22824 MB | 14.5 GB | FAIL 24/25 · AW bar −2.5 |
| qwen4-35b-gsq-iq3xxs-low | **98.0** | 4.47 | 90/100 | [92.4, 103.6] | 106.9 | 42.1 | 22824 MB | 14.5 GB | FAIL 24/25 · AW bar −6.8 |

## Verdict

**Verdict: KEEP `qwen38-27b-pi-q4xl-mtp` (Qwen3.8-27B + pi LoRA, thinking off) for the pi.dev coding agent — screen futility stop (`gpumod-95i6`).**

| | pi (v1.1.1 twin) | A1 (IQ3_XXS, high) | A2 (IQ3_XXS, low) |
|---|---:|---:|---:|
| Coding (L1-L5, 5 iterations) | 97.0, 24/25 levels | 95.0, 24/25 levels | **98.0, 24/25 levels** |
| PASS all coding (min 100, 25/25) | no | no | no |
| Time to finished answer, coding (Tc) | **6.62 s** | 24.84 s (×3.8) | 13.64 s (×2.1) |
| Time to finished answer, AgentWorld (Ta) | 38.7 s | **22.4 s** | 27.8 s |
| AgentWorld score (n = 14, own `--sampler` protocol) | **58.9** | 46.4 | 42.1 |

Why KEEP pi:

- **The screen promotion rule is 25/25 levels AND E2 AND AgentWorld ≥ AW(pi) − 10 (bar 48.93). No challenger is promotion-eligible, so the quality-first-v1 final (gpumod-n40t.2) never runs** — the futility stop is a pre-registered outcome of `gpumod-95i6`; `screen/promotion.json` (`futility: true`) reproduces it via `gpumod.benchmarks.screen_promotion --check`, and `verdict.json` (verdict.py from the screen dir, run under its own stricter `q545+E1+E2` rule with no −10 allowance) records the same KEEP.
- **A2 (`-low`) scores 98.0 coding at 2.06× pi's Tc**: above pi's 97.0 and q545's thinking arm (97.0, 25.0 s, > 3× pi), below the retune screen's `-low` arm (100.0, 1.71× pi's Tc, but 37.1 AW). It is still outside the pre-registered ≤ 2× speed cap. The screen rule requires all three conditions and A2 fails two of them: one L5 miss (24/25) and AW 42.1, 6.8 points under the bar.
- **A1 (`high`) fails the same two ways**: one L2 miss and AW 46.4, 2.5 under the bar, at 3.8× pi's Tc.
- **The challenger ran MTP-less against an MTP-n2 incumbent.** The smoke ladder rejected the GSQ build's embedded MTP draft head on this host (rung (c): every ctx where draft-mtp loads leaves < 1000 MiB VRAM free — 768 at 393216, 204 at 458752 with `--ubatch-size 256`, load OOM at 458752+ub512); the freed VRAM went to context instead (524288 vs pi's 163840). The ≤ 2× speed-cap rule is unchanged, so pi keeps its drafting advantage by design.
- **The Q8_0 n-gram table is unbenchmarked upstream** (card: all card numbers were measured with the BF16 table, which cannot fit this host's RAM). The end-task numbers here are its first benchmark; a BF16-table re-run is the natural follow-up if the family is revisited.

Errata / context:

1. **All three screen misses are partial test credit scored 0** (the grader-artifact family of gpumod-n40t.4): pi it3 L4 (1/2 tests, 0/15), A1 it4 L2 (2/3 tests, 0/25), A2 it4 L5 (4/5 tests, 0/10). Stored results are not re-scored in place — the erratum is tracked in `gpumod-ckpk`. This does not change the verdict: even with its level re-scored as a pass, each challenger still misses the AgentWorld bar on its own numbers.
2. **This is the screen report, not the final run.** 5 iterations per arm (25 levels): one failed level moves an arm from eligible to not eligible. No final follows here — the futility stop is the end point (Stage 3 was conditional on a promoted finalist).
3. pi scores AW 58.9 under its own `non_thinking` recipe — higher than the 47.5 of the retune screen — so the −10 allowance bar was 48.93, not 37.5.
4. At n = 14 the AgentWorld gaps are noisy: the paired difference against pi has a standard error of about 8 points for A1 and 6 for A2. The screen rule is a rule on means and was applied as pre-registered.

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
| `qwen38-27b-pi-q4xl-mtp-nb` | `unsloth/Qwen3.8-27B-GGUF` | dense-27B+mtp+lora | UD-Q4_K_XL | 16.4 GB | NON_THINKING | 7128 |
| `qwen4-35b-gsq-iq3xxs` | `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` | moe-35B-A3B+engram-ngram | IQ3_XXS + ngram Q8_0 | 14.5 GB | QWEN4_THINKING | 7134 |
| `qwen4-35b-gsq-iq3xxs-low` | `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` | moe-35B-A3B+engram-ngram | IQ3_XXS + ngram Q8_0 | 14.5 GB | QWEN4_THINKING | 7135 |

## Performance

Prefill = Σprompt tokens / Σprefill time; draft accept = Σaccepted / Σdrafted; max ctx = max(cached + prompt + generated) per coding level. AW throughputs are token-weighted (Σtokens / Σms) from raw server timings; older AgentWorld results without them fall back to the mean of per-request rates. Reasoning tokens are approximate on llama-server (re-tokenized text). — = not reported (legacy run or no drafter).

| Model | Prefill t/s | Draft accept | Median answer (s) | Max ctx | Median reasoning tok | AW prefill t/s | AW decode t/s | AW draft accept | AW median reasoning tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen38-27b-pi-q4xl-mtp-nb | 75.6 | 87.8% | 5.4 | 1121 | — | 1322.5 | 58.2 | 96.2% | — |
| qwen4-35b-gsq-iq3xxs | 411.0 | — | 24.4 | 5142 | 1156 | 4009.5 | 91.1 | — | 21 |
| qwen4-35b-gsq-iq3xxs-low | 363.5 | — | 13.1 | 4726 | 319 | 4010.1 | 93.5 | — | 25 |

## Coding suite (L1-L5)

Per-level pass counts (of N iterations) and mean score.

| Model | L1 | L2 | L3 | L4 | L5 | Score |
|---|---:|---:|---:|---:|---:|---:|
| qwen38-27b-pi-q4xl-mtp-nb | 5/5 | 5/5 | 5/5 | 4/5 | 5/5 | 97.0 |
| qwen4-35b-gsq-iq3xxs | 5/5 | 4/5 | 5/5 | 5/5 | 5/5 | 95.0 |
| qwen4-35b-gsq-iq3xxs-low | 5/5 | 5/5 | 5/5 | 5/5 | 4/5 | 98.0 |

## AgentWorldBench (world-modeling)

Five-dimensional reference-grounded judge, 0-100 per domain.

| Model | MCP | SEARCH | TERMINAL | SWE | ANDROID | WEB | OS | Overall | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen38-27b-pi-q4xl-mtp-nb | 52.5 | 32.5 | 47.5 | 97.5 | 75.0 | 27.5 | 80.0 | 58.9 | 14/14 |
| qwen4-35b-gsq-iq3xxs | 35.0 | 32.5 | 32.5 | 27.5 | 65.0 | 37.5 | 95.0 | 46.4 | 14/14 |
| qwen4-35b-gsq-iq3xxs-low | 27.5 | 20.0 | 12.5 | 100.0 | 50.0 | 35.0 | 50.0 | 42.1 | 14/14 |

### Judge dimensions (mean 1-5)

| Model | Format | Factuality | Consistency | Realism | Quality | Judge |
|---|---:|---:|---:|---:|---:|---|
| qwen38-27b-pi-q4xl-mtp-nb | 4.07 | 2.57 | 3.43 | 3.64 | 3.07 | opus |
| qwen4-35b-gsq-iq3xxs | 3.64 | 2.14 | 3.07 | 3.00 | 2.43 | opus |
| qwen4-35b-gsq-iq3xxs-low | 3.29 | 2.14 | 2.93 | 2.79 | 2.29 | opus |

## Methodology caveats

- SCREEN, not the final run: 5 coding iterations per arm (25 levels). Promotion rule: 25/25 levels AND E2 AND AgentWorld >= AW(pi) - 10 (promotion.json, gpumod.benchmarks.screen_promotion); the final ADOPT/KEEP rule is quality-first-v1 (gpumod-n40t.2) — skipped on the futility stop.
- All arms on llama.cpp v1.1.1. The pi arm is qwen38-27b-pi-q4xl-mtp-nb, a twin of the production pick that differs only in build/port/alias; thinking OFF.
- AgentWorld runs the deciding protocol only: each arm's own sampler recipe via --sampler (pi-nb non_thinking; both GSQ arms qwen4_thinking, temp 1.0 = the card defaults). --gen-max-tokens 32768.
- Context and KV come from the presets: GSQ arms 524288 q8_0 K/V, --ple ngram Q8_0 (lazy CPU mmap, PLE-only), NO MTP (smoke ladder rejected it) while pi runs MTP n2 at 163840 q4_0 K/V (its preset, qwen38-27b-pi-q4xl-mtp-nb.yaml).
- The -low arm sets reasoning_effort low server-side. One untimed warm-up request per arm runs before iteration 1; major faults are logged per arm in isolation.log.
