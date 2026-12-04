**Pick for the pi.dev coding agent: `qwen38-27b-pi-q4xl-mtp` (Qwen3.8-27B + pi LoRA, thinking off).**

| | pi | Best thinking arm |
|---|---:|---:|
| Coding (L1-L5, 15 iterations) | **100.0**, every level 15/15 | 100.0 (Inkling NVFP4) |
| Time to finished answer, coding | **6.4 s** | 21.6 s (Caveling) |
| Time to finished answer, AgentWorld | **39.8 s** | 60.9 s (qwen36 twin) |
| AgentWorld score (n = 14) | 55.4 | 56.4 (qwen36 twin, 95% CI [38.7, 74.2]) |
| Decode | 69.7 t/s | 76.1 t/s (qwen36 twin) |
| Adopted context / VRAM peak | 163840 / 22966 MiB | — |

Why pi:

- **It is the only arm that is both perfect and fast on coding.** It passes all 75 coding levels and answers in 6.4 s on average, about 3.4× faster than the fastest thinking arm. In an agent loop, that time saving repeats on every turn.
- **It gives up nothing measurable on world-modeling.** Its AgentWorld score of 55.4 is 1.0 below the best arm, well inside that arm's 95% CI, and it gets there in 39.8 s per sample against 60.9 s.
- **It spends no tokens on reasoning.** Thinking is off, so the mean output is 342 tokens per coding level against 1,402–7,505 for the thinking arms. That keeps the agent's context free for code and tool output.
- **It fits the card with a 160K context** (q4_0 KV, MTP n2, 89.2% draft acceptance on coding).

The other arms:

- **qwen36-27b-mtp-q4 (incumbent twin):** best AgentWorld point estimate and fastest decode, but it scores 96.0 on coding and needs 104.0 s per coding answer.
- **Caveling-2-Mini NVFP4:** the cheapest thinking arm (21.6 s, 98.3 coding), but it has the lowest draft acceptance (40.4%), and its context is capped at 98K because decode drops at 256K.
- **Inkling-2-Mini (Q4_K_XL and NVFP4):** 98.3–100.0 coding, but the slowest on AgentWorld (109.2–158.1 s) and the lowest AgentWorld scores (44.3–48.6).

Limits of this verdict: L1-L5 is saturated (every arm scores 96–100), and AgentWorld with n = 14 is directional only. The pick rests on time to a correct answer, not on a quality gap. pi is a thinking-off arm, so the comparison is "fast correct answer without reasoning" against "reasoning models". It is not a like-for-like ranking. Next challenger: Qwen4-35B-A3B (gpumod-q545), benchmarked against pi on the same build.
