# Qwen4-35B-A3B GSQ-RCO IQ3_XXS vs Qwen3.8-pi — coding + AgentWorldBench (RTX 4090, 2026-12-10)

**Date:** 2026-12-07/08 · **Host:** RTX 4090 24 GB eGPU · **Engine:** llama.cpp v1.1.1 for every arm

**Question:** a research lab (ISTA-DASLab) published a heavily compressed 3.25-bit file for
Qwen4-35B-A3B (GSQ-RCO IQ3_XXS, 14.5 GB) claiming its average score across five benchmarks
matched the full-precision 69 GB model — measured at the highest reasoning setting (xhigh).
Can this file replace our coding-agent model **pi** (`qwen38-27b-pi-q4xl-mtp`: Qwen3.8-27B +
pi LoRA, 4-bit, 16.4 GB, thinking off) on this host?

**Answer: no — keep pi.** The compressed Qwen4 file matches or beats pi on the coding suite
(the xhigh arm even runs a perfect 25/25) but loses clearly on the world-modeling test, is
2.1–4.8× slower to a finished coding answer, and its extra reasoning never engages on
agent-style tasks. See [Verdict](#verdict). Tables and charts: [REPORT.md](REPORT.md).

## TL;DR

| Arm | File | Thinking | Coding (25 levels) | World-modeling (n=14) | Time per coding answer | Verdict |
|---|---|---|---:|---:|---:|---|
| **pi** (incumbent) | 16.4 GB | off | 97.0, 24/25 | **58.9** | **6.6 s** | **KEEP** |
| GSQ IQ3_XXS (high) | 14.5 GB | on, effort high | 95.0, 24/25 | 46.4 | 24.8 s | not eligible |
| GSQ IQ3_XXS (low) | 14.5 GB | on, effort low | 98.0, 24/25 | 42.1 | 13.6 s | not eligible |
| GSQ IQ3_XXS (xhigh) — added after the fact | 14.5 GB | on, effort xhigh | **100.0, 25/25** | 38.2 | 31.9 s | not eligible |

> **Erratum (gpumod-ckpk, fence-v2, 2026-12-12):** Two of the three failed levels in this screen
> were graded on an earlier draft fence: `qwen38-27b-pi-q4xl-mtp-nb/iter_03/L4` and
> `qwen4-35b-gsq-iq3xxs/iter_04/L2`. The fence-v2 rule (last self-contained answer fence,
> gpumod-n40t.4) grades the final answer, which passes. Under fence-v2: pi L4 4/5 → 5/5,
> levels 24/25 → 25/25, coding 97.0 → 100.0; GSQ high L2 4/5 → 5/5, levels 24/25 → 25/25,
> coding 95.0 → 100.0. pi then holds PASS, so case 2 → case 1 of the verdict rule. The Caveats
> line that calls three of the four failed levels "partial test credit scored as 0" is wrong for
> these two: they were fence-selection errors. The third miss,
> `qwen4-35b-gsq-iq3xxs-low/iter_04/L5` (4/5 tests), stays a real failure. Stored results are
> not re-scored: the `screen/` result JSONs, the artifacts, `REPORT.md`, `screen/promotion.json`,
> `verdict-section.md`, `verdict.json` and every number on this page are as first graded.
> Verdict unchanged: KEEP pi; GSQ high still misses the world-modeling bar (46.4 < 48.93), and no
> Qwen4 arm meets it.
>
> **Erratum (gpumod-vzb2, 2026-12-14):** The test counts in the preceding erratum are wrong. The
> stored validations say: pi `qwen38-27b-pi-q4xl-mtp-nb/iter_03/L4` is tests_passed **1 of 2**
> (`screen/result_qwen38-27b-pi-q4xl-mtp-nb.json`, iterations[2].levels[3]), and GSQ high
> `qwen4-35b-gsq-iq3xxs/iter_04/L2` is tests_passed **2 of 3**
> (`screen/result_qwen4-35b-gsq-iq3xxs.json`, iterations[3].levels[1]) — not 4/5 → 5/5 in either
> case. The knock-on numbers in the preceding erratum were re-derived from the stored result JSONs
> plus the grader-corpus fence-v2 regrade rows (both levels pass under fence-v2, rule
> `final_self_contained`) and hold as stated: pi levels 24/25 → 25/25, coding 97.0 → 100.0; GSQ
> high levels 24/25 → 25/25, coding 95.0 → 100.0. Verdict unchanged.

## What happened

- **The card-fidelity arm is the best coder and the worst world-modeler.** The xhigh arm —
  the effort level the publisher's own numbers are measured at — scored a perfect 100.0 on
  the coding suite, the only perfect run in this screen. But its world-modeling score (38.2)
  is the lowest of the three Qwen4 arms and 20.7 points behind pi. More reasoning effort did
  not help the agent test: on AgentWorldBench the Qwen4 arms produced about 20 reasoning
  tokens per answer regardless of the effort setting, against ~1150 on the coding suite.
- **Every arm missed the promotion bar.** A challenger had to pass all 25 coding levels AND
  score within 10 points of pi's 58.9 world-modeling. The xhigh arm passed the first
  condition and failed the second by 10.7; the other two failed both.
- **Speed: pi is 2.1–4.8× faster to a finished answer.** pi thinks off (6.6 s per answer);
  the Qwen4 arms think, and xhigh thinks longest (31.9 s). The comparison rule caps a
  challenger at 2× pi's time, so none of the Qwen4 arms can be adopted on speed either.
- **The compressed file itself is fine.** At 14.5 GB vs pi's 16.4 GB, the 3.25-bit file
  matches pi's coding quality — the losses are on world-modeling and speed, not on the
  quantization breaking the model.

## Verdict

**KEEP pi (`qwen38-27b-pi-q4xl-mtp`) as the coding-agent model on this host.** Because no
challenger was promotion-eligible, the planned final round never ran — the screen's
pre-registered "stop early when nothing qualifies" outcome, now re-confirmed with the xhigh
arm. The machine-readable verdicts: `screen/promotion.json` (re-checked) and
`verdict.json` (recomputed over all four arms).

## How we test

| Component | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 4090, 24564 MiB (eGPU, PCIe Gen1) |
| NVIDIA driver | 580.159.03 (open kernel modules; loaded for the whole run window) |
| Host RAM | 29 GiB |
| Engine | llama.cpp v1.1.1, same build for every arm |
| Isolation | Production unit blocked, mode `blank`, eGPU link-integrity check, per-arm watchdog; 0 contamination lines in the log |

**The models**

- **pi** (`qwen38-27b-pi-q4xl-mtp-nb`) — the production coding-agent model of this host: a
  dense Qwen3.8-27B (thinking off) in Unsloth's 4-bit GGUF
  ([unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)), with a
  0.3 GiB LoRA adapter applied on top — reinforcement-learning-trained inside the pi.dev
  coding agent on the BF16 base weights
  ([harness-hub/Qwen3.8-27B-pi-adapted-GGUF](https://huggingface.co/harness-hub/Qwen3.8-27B-pi-adapted-GGUF)),
  plus a separate MTP draft head (also from the unsloth repo) that speculatively drafts the
  next tokens and makes pi fast. The bench arm is this exact production stack, byte-for-byte.
- **The challenger** (`qwen4-35b-gsq-iq3xxs`, plus its `-low` and `-xhigh` effort variants) —
  Qwen4-35B-A3B, a newer mixture-of-experts model (35B total, ~3B active per token),
  compressed by ISTA-DASLab to 3.25 average bits per weight with their GSQ-RCO method
  ([ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)).
  The repo also ships an "engram" n-gram table attached at runtime
  (the Q8_0 build, 21.8 GB — the BF16 build does not fit this host's RAM).

| Arm | Sources | Architecture | Quant | GGUF | Sampler |
|---|---|---|---|---:|---|
| `qwen38-27b-pi-q4xl-mtp-nb` | [unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) (base + MTP draft) + [harness-hub/Qwen3.8-27B-pi-adapted-GGUF](https://huggingface.co/harness-hub/Qwen3.8-27B-pi-adapted-GGUF) (LoRA) | dense-27B + MTP + LoRA | UD-Q4_K_XL | 16.4 GB | non-thinking (temp 0.7) |
| `qwen4-35b-gsq-iq3xxs` (-low, -xhigh) | [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) (model + `ngram/Q8_0` table) | MoE-35B-A3B + n-gram table | IQ3_XXS + Q8_0 table | 14.5 GB | thinking (temp 1.0) |

The GSQ file needs a companion 21.8 GB "engram" n-gram table; it never uses GPU memory —
the engine memory-maps it from the SSD and reads only the rows each token needs. The
publisher measured their numbers with the larger 41 GB BF16 version of that table; we used
the Q8_0 one because the BF16 file does not fit this host's RAM (a follow-up measurement was
considered and declined: ~41 GB of table against 29 GiB of RAM leaves too little headroom,
and the publisher-adjacent data shows the BF16 table is no more accurate).

**Axis 1 — coding suite (L1-L5).** Five benchmark tasks (queue, retry with backoff, priority
scheduling, find-and-fix a concurrency bug, compose all three), 5 iterations each = 25
levels per arm. A level passes only when the generated code passes its test suite; the score
is the pass rate weighted by level. Fast and decisive: pi's MTP drafting makes it the
fastest arm by design.

**Axis 2 — AgentWorldBench (world-modeling).** From the [Qwen/AgentWorldBench](https://huggingface.co/datasets/Qwen/AgentWorldBench)
dataset, 7 domains (MCP servers, search, terminal, SWE, Android, web, OS), 2 samples per
domain = **14 scored tasks per arm**. The model sees an action history plus the current
action and must predict what the environment does next; a judge (Claude Opus, via
`claude -p`, subscription auth) scores that prediction 0-100 against the ground truth on
five dimensions (format, factuality, consistency, realism, quality). Each arm runs with its
own recommended sampler settings.

**Decision rule (set before the run).** A challenger is promotion-eligible only if it passes
all 25 coding levels AND its world-modeling score is at least pi's minus 10. If nothing
qualifies, the final round is skipped ("futility stop") — that outcome was pre-registered.

## Caveats

- **This is a screen, not a final run** — 5 iterations per arm means one failed level moves
  an arm from eligible to not eligible. Three of the four failed levels across all arms were
  grading-script artifacts (partial test credit scored as 0, tracked separately); re-scoring
  them as passes would not change the verdict — every challenger still misses the
  world-modeling bar on its own numbers.
- **n = 14 on the world-modeling axis is directional.** The paired standard error against pi
  is roughly 6-8 points; the high-effort arm's 2.5-point shortfall is inside that noise. The
  xhigh arm's 20.7-point gap is outside it.
- **The Qwen4 arms ran without speculative drafting** (their embedded draft head does not fit
  next to the 512K context we gave them on this card), while pi keeps its MTP drafting — the
  speed comparison is by design unfavorable to them.
- **The xhigh arm was added after the screen** to answer exactly this question: "the
  publisher's numbers are measured at xhigh — did the screen use the wrong setting?" Same
  script, same protocol, no rule change; its rows are a disclosure, not a rule edit.

## Files

- [REPORT.md](REPORT.md) — generated report (tables, charts, verdict section)
- [screen/run_screen.sh](screen/run_screen.sh) — the driver; the run's isolation log (`screen/isolation.log`) is kept off-repo like every bench's `*.log`
- `screen/result_*.json`, `screen/result_agentworld_*.json` — per-arm raw results
- [smoke/ladder.md](smoke/ladder.md) — pre-run configuration checks (context size, MTP fit, RAM headroom, effort probe)
- `verdict-section.md` — the hand-written verdict source that REPORT.md embeds

## Related

- [2026-12-05 retune](../20261205_qwen4_retune_vs_qwen38pi/README.md) — the 4-bit Qwen4 family vs pi: same conclusion
- [2026-12-04 first Qwen4 comparison](../20261204_qwen4_35b_a3b_vs_qwen38pi/README.md) — Qwen4-35B-A3B (4-bit) vs pi: same conclusion
- Publisher files: [ISTA-DASLab GGUF repo](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF),
  [evaluation setup](https://github.com/IST-DASLab/GSQ-RCO), [GSQ paper](https://arxiv.org/abs/2604.18556), [RCO paper](https://arxiv.org/abs/2605.00649)
- Full file-provenance table for every model used on this host: [Methodology — GGUF sources](../README.md#gguf-sources-provenance)
