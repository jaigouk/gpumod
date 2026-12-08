# pi options screen — training sampling, xhigh thinking, Q5_K_XL base under the LoRA (RTX 4090, 2026-12-08)

**Date:** 2026-12-08 · **Host:** RTX 4090 24 GB eGPU · **Engine:** llama.cpp v1.1.1 for every arm

**Question:** our production coding-agent model **pi** (`qwen38-27b-pi-q4xl-mtp`: a dense
Qwen3.8-27B, thinking off, 4-bit base, with the pi LoRA adapter and an MTP draft head) was
serving with settings the pi adapter's own publisher never recommended: a different sampler
(temp 0.7 / top-p 0.8 instead of the "training sampling" temp 0.8 / top-p 1.0), a 4-bit base
under the adapter (which was trained on BF16 weights — "the closer the base, the closer to
the trained behavior"), and thinking never turned on. Which of the publisher's three
suggestions actually improves pi on our workload — and can we afford the speed cost?

**Answer: adopt the Q5_K_XL base (S3); keep everything else.** The 5-bit base is the only
arm that raised quality (world-modeling 60.0 vs pi's 53.2, coding still a perfect 25/25)
while staying inside the pre-registered speed caps (×1.69 / ×1.37). The card's training
sampling was a wash. Thinking at xhigh made everything worse. See
[Verdict](#verdict). Tables and charts: [REPORT.md](REPORT.md).

## TL;DR

| Arm | Base under the LoRA | Thinking | Coding (25 levels) | World-modeling (n=14) | Time per coding answer | Verdict |
|---|---|---|---:|---:|---:|---|
| **pi** (incumbent) | 4-bit (16.4 GB) | off | 100.0, 25/25 | 53.2 | **6.5 s** | KEEP |
| S1 training sampling | 4-bit (16.4 GB) | off | 100.0, 25/25 | 49.6 | 7.0 s | qualified, loses the rank |
| S2 xhigh | 4-bit (16.4 GB) | on, effort xhigh | 100.0, 25/25 | 40.4 | 218.1 s | knowledge arm, never adoptable |
| **S3 Q5_K_XL base** | **5-bit (19.5 GB)** | off | 100.0, 25/25 | **60.0** | 11.0 s | **ADOPT** |

(A fourth arm, a 6-bit base, never reached the screen: its weights alone are 23.6 GB and the
card could not allocate memory for it at any eligible context size — checked in the pre-run
configuration pass, as pre-registered.)

## What happened

- **The 5-bit base is a real quality gain.** With the same LoRA and the same prompts, the
  Q5_K_XL base lifted the world-modeling score from 53.2 to 60.0 (+6.8) while every coding
  level still passed. That is the publisher's "closer to the BF16 it trained on" claim
  paying off — the Q4 base is simply further from the weights the adapter was trained on.
- **The cost is speed, paid inside the caps.** The Q5 base is 3.2 GB heavier, and the MTP
  draft head no longer fits next to it — so the adopted arm runs without speculative
  drafting at 33 TPS instead of 69, and a coding answer takes 11.0 s instead of 6.5 s
  (×1.69). The pre-registered rule allowed up to 2× on both time axes, quality-first.
- **Thinking on at xhigh is a regression, not an option.** The xhigh arm produced ~10,300
  reasoning tokens per coding level (the off baseline produces zero), took 33.6× longer to
  a finished answer — and scored *worse* on world-modeling (40.4, −12.8). This matches the
  publisher's own quality-neutral-at-×4-tokens finding, amplified: on our workload the
  extra thinking never pays for itself. The arm was pre-registered as a knowledge arm (it
  could not be adopted), and the smoke stage confirmed the Qwen3.8 template really engages
  xhigh (10,303 mean reasoning tokens vs 0 for thinking off — no silent fallback).
- **The card's training sampling is a wash.** temp 0.8 / top-p 1.0 / top-k off / no
  penalties: perfect coding at ×1.08 the time, but world-modeling 3.6 points below pi. The
  production sampler (temp 0.7 / top-p 0.8) stays.
- **The 6-bit and 8-bit bases remain out of reach on this 24 GB card.** The 6-bit file's
  weights alone leave ~0.4 GB before the adapter, the KV cache and compute buffers; the
  8-bit file (28.6 GB) and the merged 8-bit model do not fit at all.

## Verdict

**ADOPT `qwen38-27b-pi-q4xl-mtp-q5xl` — the production preset switches to the Q5_K_XL base,
MTP-less, at 147456 context.** The verdict was recomputed by the pre-registered rule module
(pass all 25 levels AND world-modeling ≥ pi − 10 AND both times ≤ 2× pi; the winner ranked
by levels, coding mean, world-modeling, then time — no hand-flipped verdict). The S2 xhigh
arm answered its knowledge question and is not a candidate; S1 qualified under the rule but
loses the rank to S3 on world-modeling.

Limits, stated: this is a screen (5 iterations per level), the world-modeling margin (+6.8
at n = 14) is inside the paired noise band of ~6–8 points, and the adoption rides the
pre-registered rule rather than a significance claim. The production preset change is a
separate follow-up commit and needs a fresh preflight pass before it serves.

**Operator decision (2026-12-08, after serving the adopted config for a few hours): the
production preset went back to the Q4_K_XL + MTP stack.** The rule's 2× speed cap made the
Q5 base adoptable, but in interactive use a halved decode rate (~33 vs ~69 TPS) outweighs
a world-modeling gain that sits inside the noise band. The Q5 result stands as a finding;
revisit if a future host can fit the MTP draft head next to the Q5 base.

## How we test

| Component | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 4090, 24564 MiB (eGPU, PCIe Gen1) |
| NVIDIA driver | 580.159.03 (open kernel modules; loaded for the whole run window) |
| Host RAM | 29 GiB |
| Engine | llama.cpp v1.1.1, same build for every arm |
| Isolation | Production unit blocked, mode `blank`, eGPU link-integrity check, per-arm watchdog; 0 contamination lines in the log |

**The models**

- **pi** (`qwen38-27b-pi-q4xl-mtp-nb`) — the production coding-agent stack: a dense
  Qwen3.8-27B (thinking off) in Unsloth's 4-bit GGUF
  ([unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)), with a
  0.3 GiB LoRA adapter on top — reinforcement-learning-trained inside the pi.dev coding
  agent on the BF16 base weights
  ([harness-hub/Qwen3.8-27B-pi-adapted-GGUF](https://huggingface.co/harness-hub/Qwen3.8-27B-pi-adapted-GGUF))
  — plus a separate MTP draft head (also from the unsloth repo) that makes pi fast. The
  bench arm is this exact production stack, byte-for-byte.
- **S1/S2** are the same stack with one setting changed each (the sampler recipe, or
  thinking effort xhigh via the model's chat template) — no new files.
- **S3/S4** swap the base GGUF for Unsloth's Q5_K_XL / Q6_K_XL re-quantizations of the same
  model (same repo), keeping the LoRA, the draft head (S3's did not fit) and the sampler.

| Arm | Sources | Architecture | Quant | GGUF | Sampler |
|---|---|---|---|---:|---|
| `qwen38-27b-pi-q4xl-mtp-nb` (incumbent) | [unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) (base + MTP draft) + [harness-hub/Qwen3.8-27B-pi-adapted-GGUF](https://huggingface.co/harness-hub/Qwen3.8-27B-pi-adapted-GGUF) (LoRA) | dense-27B + MTP + LoRA | UD-Q4_K_XL | 16.4 GB | non-thinking (temp 0.7) |
| `qwen38-27b-pi-q4xl-mtp-sampler08` | same files as the incumbent | dense-27B + MTP + LoRA | UD-Q4_K_XL | 16.4 GB | the card's training sampling (temp 0.8, top-p 1.0, top-k off) |
| `qwen38-27b-pi-q4xl-mtp-xhigh` | same files as the incumbent | dense-27B + MTP + LoRA | UD-Q4_K_XL | 16.4 GB | non-thinking recipe, thinking on at xhigh (template kwarg) |
| `qwen38-27b-pi-q4xl-mtp-q5xl` | [unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) (base) + the pi LoRA | dense-27B + LoRA (no MTP: does not fit) | UD-Q5_K_XL | 19.5 GB | non-thinking (temp 0.7) |
| `qwen38-27b-pi-q4xl-mtp-q6xl` | [unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) (base) | dense-27B + LoRA | UD-Q6_K_XL | 23.6 GB | rejected before the screen (memory), never run |

**Axis 1 — coding suite (L1-L5).** Five benchmark tasks (queue, retry with backoff, priority
scheduling, find-and-fix a concurrency bug, compose all three), 5 iterations each = 25
levels per arm. A level passes only when the generated code passes its test suite.

**Axis 2 — AgentWorldBench (world-modeling).** From the
[Qwen/AgentWorldBench](https://huggingface.co/datasets/Qwen/AgentWorldBench) dataset, 7
domains (MCP servers, search, terminal, SWE, Android, web, OS), 2 samples per domain = **14
scored tasks per arm**. The model sees an action history plus the current action and must
predict what the environment does next; a judge (Claude Opus, via `claude -p`) scores that
prediction 0-100 on five dimensions (format, factuality, consistency, realism, quality).

**Decision rule (set before the run).** An arm is adoptable only if it passes all 25 coding
levels AND its world-modeling score is at least pi's minus 10 AND both time-to-answer axes
stay within 2× pi's. Thinking-on-at-xhigh was pre-registered as a knowledge arm: measured,
never adoptable. Arms are ranked by levels passed, then coding mean, then world-modeling,
then time.

## Files

- [REPORT.md](REPORT.md) — generated report (tables, charts, verdict section)
- [screen/run_screen.sh](screen/run_screen.sh) — the driver; the run's isolation log
  (`screen/isolation.log`) is kept off-repo like every bench's `*.log`
- `screen/result_*.json`, `screen/result_agentworld_*.json` — per-arm raw results
- [smoke/ladder.md](smoke/ladder.md) — pre-run configuration checks (context size, MTP fit,
  RAM headroom, the xhigh template probe)
- `verdict-section.md` — the hand-written verdict source that REPORT.md embeds

## Related

- [2026-12-10 GSQ screen](../20261210_gsq_iq3xxs_vs_qwen38pi/README.md) — a compressed
  challenger family vs the same pi stack (KEEP outcome, same two axes)
- [2026-12-05 retune](../20261205_qwen4_retune_vs_qwen38pi/README.md) — the Qwen4 family vs
  pi
- Publisher files: [unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF),
  [harness-hub/Qwen3.8-27B-pi-adapted-GGUF](https://huggingface.co/harness-hub/Qwen3.8-27B-pi-adapted-GGUF)
  (the adapter card with the training-sampling / BF16-base / thinking-on claims)
- Full file-provenance table for every model used on this host:
  [Methodology — GGUF sources](../README.md#gguf-sources-provenance)
