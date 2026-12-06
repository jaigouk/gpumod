**Verdict: KEEP `qwen38-27b-pi-q4xl-mtp` (Qwen3.8-27B + pi LoRA, thinking off) for the pi.dev coding agent — screen futility stop (C4/C5, `gpumod-bqt2.4`/`bqt2.5`).**

| | pi (v1.1.1 twin) | -low (S1) | -t06 (S2) | -e8 (S3) | -iq4nl-e8 (S4) |
|---|---:|---:|---:|---:|---:|
| Coding (L1-L5, 5 iterations) | 97.0, 24/25 levels | **100.0, 25/25** | 93.0, 23/25 | 93.0, 23/25 | 98.0, 24/25 |
| PASS all coding (min 100, 25/25) | no | **yes** | no | no | no |
| Time to finished answer, coding (Tc) | **6.81 s** | 11.66 s (×1.7) | 20.14 s (×3.0) | 23.42 s (×3.4) | 21.74 s (×3.2) |
| Time to finished answer, AgentWorld (Ta) | 36.0 s | **17.0 s** | 25.6 s | 19.4 s | 21.4 s |
| AgentWorld score (n = 14, own `--sampler` protocol) | **47.5** | 37.1 | 45.7 | 43.2 | 45.7 |

Why KEEP pi:

- **The screen promotion rule is 25/25 levels AND E2 AND AgentWorld ≥ AW(pi) − 10 (bar 37.5). No challenger is promotion-eligible, so C5's final run is skipped** (the futility stop is a pre-registered outcome of `gpumod-bqt2.4`; `screen/promotion.json` re-checks it with `gpumod.benchmarks.screen_promotion`).
- **S1 (`-low`) is the near miss.** It is the only arm with a perfect 25/25 coding screen and the fastest Qwen4 arm on both Tc and Ta. It misses the AgentWorld bar by 0.36 points — on 14 samples, about one judge point on one sample. The rule and bar were pre-registered, so this page does not move them after the fact.
- **S2, S3 and S4 fail on coding** (23–24 of 25 levels; failures in the README). Under the q545 E1 rule (AW ≥ pi's 47.5) every challenger fails too; under E2 all four arms hold (≥ 131072 ctx, needles found, ≥ 1000 MiB free).
- **AgentWorld is protocol-sensitive.** pi scores 47.5 under its own `non_thinking` recipe and 57.5 under q545's single-temperature `--gen-temp 0.6` protocol, so the 10-point bar is drawn against the deciding protocol (each arm's own `--sampler`). C6b re-decides under the stamped `--sampler` protocol.

What Qwen4 does offer: 30% more context (212992 vs 163840 tokens) in the same VRAM, 42–50% faster decode, and AgentWorld answers 26–53% sooner. None of the screened recipes beats pi on accuracy, and only `-low` comes close.

1. **Known grader artefact (gpumod-n40t.4).** pi's screen miss (it4 L4) graded an abandoned 2612-char draft fence (1/2) instead of the final 684-char answer (2/2); pi was really 25/25. The same artefact affects q545's pi it9 L4. The fence-v2 rule will fix extraction; stored results are not re-scored in place — the erratum is tracked in `gpumod-ckpk`. This does not change the verdict: pi still holds the baseline AW score, and every challenger still fails on its own numbers.
2. **This is the screen report, not the final run.** 5 iterations per arm (25 levels): one failed level moves an arm from eligible to not eligible. C6b (`gpumod-bqt2.8`) re-runs 15 iterations under the `quality-first-v1` decision rule (non-inferiority margins, paired AgentWorld, Holm correction) and generates the dedicated final report.
