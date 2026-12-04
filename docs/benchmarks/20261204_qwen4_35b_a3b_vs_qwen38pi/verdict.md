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

1. Re-scored by gpumod-a7v7. As first graded, the arm scored 92.0 with 67/75 levels: five of its L4 levels (iterations 1, 3, 4, 5, 15) failed because the extractor graded a short snippet quoting the bug instead of the full fix that came after it. The fixed extractor grades the longest python fence that parses; the result JSONs were re-scored in place (5 fail→pass, 0 pass→fail). Re-scored, the arm scores 97.0 [91.9, 102.1] with 72/75 levels and a minimum of 65. That is still a FAIL, and the verdict does not change. The table and REPORT.md show the re-scored grades.
