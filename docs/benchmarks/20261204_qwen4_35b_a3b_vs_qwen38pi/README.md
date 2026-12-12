# Qwen4-35B-A3B (4-bit) vs Qwen3.8-pi — coding + AgentWorldBench (RTX 4090, 2026-12-04)

The tables and charts that `scripts/run_benchmarks.py` generates are in
[REPORT.md](REPORT.md), which `run_bench.sh` rewrites (`REPORT_ONLY=1` regenerates it from the
committed result JSONs without the GPU). This README is written by hand. Every number in it
comes from a committed file in this directory: the `result_*.json` files,
[vram_peak.tsv](vram_peak.tsv) and `smoke/`. The run's `isolation.log` is cited
below but kept off-repo (`*.log` is gitignored).

**Question:** can Qwen4-35B-A3B (4-bit) replace `qwen38-27b-pi-q4xl-mtp`, the pick from the 2026-12-03 comparison, for the
pi.dev coding agent? **Answer: no. KEEP pi** (see [Verdict](#verdict)).

**The models**

- **pi** (`qwen38-27b-pi-q4xl-mtp-nb`, the incumbent) — dense Qwen3.8-27B (thinking off) in
  Unsloth's 4-bit GGUF ([unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF))
  + the 0.3 GiB pi LoRA adapter
  ([harness-hub/Qwen3.8-27B-pi-adapted-GGUF](https://huggingface.co/harness-hub/Qwen3.8-27B-pi-adapted-GGUF))
  + an MTP draft head (unsloth repo).
- **Qwen4-35B-A3B** (`qwen4-35b-a3b-iq4xs`, `qwen4-35b-a3b-iq4xs-nothink`) — a newer
  mixture-of-experts thinking model (35B total, ~3B active per token), in Unsloth's dynamic
  4-bit quant ([unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF));
  one arm thinks, one runs with thinking switched off.

**Arms** (run in this order on the eGPU host: RTX 4090 24 GB, PCIe Gen1, llama.cpp v1.1.1):

| # | Arm (service id = registry key) | Port | Class |
|---|---|---|---|
| 1 | `qwen38-27b-pi-q4xl-mtp-nb` (the incumbent: the 2026-12-03 pick on the new build) | 7128 | thinking off |
| 2 | `qwen4-35b-a3b-iq4xs-nothink` | 7127 | thinking off (`--reasoning off`) |
| 3 | `qwen4-35b-a3b-iq4xs` | 7126 | thinking |

## Decision rule (set in the epic before the run)

- **PASS** (coding) = `summary.stats.min == 100` AND all 75 `levels[].validation.passed`.
  AgentWorld is a judge score, not pass/fail.
- **Tc** = mean coding-level `duration_seconds` (75 levels). **Ta** = mean AgentWorld
  `gen_seconds` (14 samples).
- The cases:
  1. Neither passes → KEEP pi.
  2. Exactly one passes → that one wins. If only pi fails, the result is BLOCKED (re-run pi first).
  3. Both pass → ADOPT Qwen4 only if Tc(Qwen4) < 0.95 × Tc(pi) AND Ta(Qwen4) ≤ 1.05 × Ta(pi).
     Otherwise KEEP pi, because the incumbent wins ties.

## Context per arm: as many tokens as fit, without losing speed

The operator's goal was the largest context that does not cost response time, speed or
reasoning. The smoke ladder ([smoke/qwen4_ladder.md](smoke/qwen4_ladder.md)) set the Qwen4
configuration one variable at a time:

| Arm | Ctx | KV K / V | Drafter | FA | Free MiB at peak | Shallow decode t/s |
|---|---|---|---|---|---|---|
| qwen38-27b-pi-q4xl-mtp-nb | 163840 (context-tuned earlier) | q4_0 / q4_0 (MTP KV q8_0) | MTP n2 | on | 1596 | 62.2 |
| qwen4-35b-a3b-iq4xs(-nothink) | **212992** | q8_0 / q8_0 | none | auto (recipe has no flag) | 1154 (smoke) | 108.0 / 101.4 |

- **The published recipe does not fit at 163840.** With f16 K/V, every R0–R3 rung ran out of memory.
  q8_0 K/V halves the cache, to about 13.3 MiB per 1K tokens, because only 10 layers keep a KV cache.
- **MTP is not worth its VRAM on this card.** The embedded head costs about 1.4 GB. n=1 is the
  best setting: +6.6% decode, −14% prefill, acceptance 0.73. n≥2 is slower than no MTP. Every
  MTP rung at 163840 leaves under 1000 MiB free.
- **212992 is the largest context with ≥1000 MiB free.** 229376 leaves 878 MiB. Shallow decode
  is the same at every context size (~108 t/s). Needles at depths 0.1, 0.5 and 0.9 are found.
- **Decode falls with a long prompt actually in context** (~54 t/s at 211K). That is how
  attention scales, not a cost of the setting. The earlier context-tuning epic's "deep decode ≥95% of shallow" rule
  was written for a dense model, and no long Qwen4 context meets it. It is reported, not
  deciding.
- **The engram (shard 2, ~11 GB) is a lazy CPU mmap** (`--load-mode mmap --lazy-mode on
  -ot per_layer_token_embd=CPU`), paged in from SSD.

## Setup

- **Build:** llama.cpp v1.1.1 (commit `1579b02`, includes PR #33626), under
  `~/bin/llama.cpp-v1.1.1/`, for every arm. NVIDIA driver 580.159.03 (open kernel
  modules) — loaded for the whole run window. Production binaries are unchanged
  ([smoke/build.md](smoke/build.md)).
- **Model files:** HF revision and sha256 against the LFS oids for both UD-IQ4_XS shards are in
  [smoke/hashes.md](smoke/hashes.md).
- **Real units:** `template install-all`, `doctor offload`, `preflight all` PASS for all three
  arms, and `/health` plus VRAM identical to the probe ([smoke/real_units.md](smoke/real_units.md)).
- **Thinking check:** the thinking arm returns `reasoning_content`; the non-thinking arm
  returns none and no `<think>` ([smoke/respcheck.sh](smoke/respcheck.sh)).
- **Host:** about 28.6 GB usable RAM. The iGPU sidecars are stopped by `mode switch blank`
  for the whole run.

## Method

The driver is [run_bench.sh](run_bench.sh), a copy of the 2026-12-03 driver with three changes:
the three arms above, one untimed 64-token warm-up request per arm (so the first cold engram
read is not in iteration 1), and per-arm major page faults at start and end.

- **Coding (L1–L5):** `scripts/run_qwen36_benchmark.py --iterations 15 --max-tokens 32768`,
  each arm with its registry sampler.
- **AgentWorldBench:** `scripts/run_agentworld_benchmark.py --sample 2 --gen-max-tokens 32768
  --gen-temp 0.6 --judge-model opus`.
- **Isolation:** the same isolation setup as the 2026-12-03 run. The prod unit is blocked, the router leg is off, the daily
  agents are stopped, the eGPU integrity check passes, and a 30 s watchdog checks the GPU
  compute apps. **Outcome:** `isolation.log` (off-repo) has **0 CONTAMINATION lines**. Each
  arm ran once, every warm-up returned rc=0, and the prod unit was restored with `/health` OK.

## Results

| Arm | PASS | Coding ± 95% CI | Levels passed | Tc | Ta | AgentWorld ± 95% CI | Decode t/s | AW decode / prefill t/s | Draft accept | Output tok | Reasoning tok | n_truncated | VRAM idle / peak MiB | majflt Δ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen38-27b-pi-q4xl-mtp-nb | no (min 85) | 99.0 [96.9, 101.1] | 74/75 | 6.24 s | 37.3 s | 57.5 [40.0, 75.0] | 70.0 | 61.4 / 1323 | 88.8% | 331 | — | 0 | 22886 / 22968 | 613 |
| qwen4-35b-a3b-iq4xs-nothink | no (min 75) | 92.7 [86.4, 98.9] | 70/75 | 5.94 s | 21.5 s | 45.4 [29.2, 61.5] | 99.7 | 86.0 / 4677 | — | 526 | — | 0 | 22836 / 22896 | 14983 |
| qwen4-35b-a3b-iq4xs | no (min 65) | 97.0 [91.9, 102.1]¹ | 72/75¹ | 25.02 s | 24.1 s | 38.6 [23.4, 53.7] | 105.3 | 90.7 / 4631 | — | 2547 | 1354 | 0 | 22836 / 22896 | 14501 |

1. Re-scored after a grader fix (see below): as first graded, 92.0 [86.3, 97.7] and 67/75, with
   five L4 levels failed by a grader artefact. Re-scored: 97.0 [91.9, 102.1], 72/75, min 65.
   Still not PASS.

Column sources: **PASS / Levels passed:** `summary.stats.min` and
`levels[].validation.passed`. **Coding:** `summary.stats.mean`, with the 95% t-CI from REPORT.md.
**Tc / Ta:** see the decision rule. **AgentWorld:** mean of `score_0_100` with a t-CI (df 13).
**Decode:** coding `summary.tps.mean`. **AW decode / prefill:** token-weighted, from REPORT.md.
**Draft accept:** Σ`draft_n_accepted` / Σ`draft_n`. **Output / Reasoning tok:** mean per coding
level. **VRAM:** [vram_peak.tsv](vram_peak.tsv). **majflt Δ:** MainPID major faults from
`ARM_UP` to `ARM_END` in `isolation.log`.

### Where the levels fail

Every failure was re-run against its level's tests (artifacts in `artifacts/<arm>/iter_NN/`):

| Arm | Failures | Cause |
|---|---|---|
| pi-nb | L4 it 9 | real: thread-safety test `assert 0 > 0` |
| qwen4 nothink | L1 it 2, 7, 8, 12; L5 it 5 | real: L1 `get_result` raises `KeyError` for an unknown id where the test expects `None`; L5 priority ordering `KeyError: 0` |
| qwen4 thinking | L4 it 1, 3, 4, 5, 15 (now pass) | **grader artefact, re-scored:** the response opens with a 88–181-char fence that quotes the bug, then gives the full fix in a later fence. `extract_code` graded the first fence; it now grades the longest fence that parses, and the fix passes 2/2 in all five |
| qwen4 thinking | L3 it 8; L5 it 8, 10 | real: L3 wrong priority order; L5 it 10 decorated a class with an undefined `@dataclass_placeholder` |

> **Erratum (gpumod-ckpk, fence-v2, 2026-12-12):** `qwen38-27b-pi-q4xl-mtp-nb/iter_09/L4` was
> graded on an earlier draft fence. The fence-v2 rule (last self-contained answer fence,
> gpumod-n40t.4) grades the final answer, which passes. The "real" cause in the pi-nb row above,
> and "graded correctly" in the build-delta note below, are superseded. Under fence-v2:
> L4 14/15 → 15/15, levels 74/75 → 75/75, coding 99.0 → 100.0, min 85 → 100, PASS no → yes, so
> rule 1 → rule 2 (pi holds PASS and no Qwen4 arm does). Stored results are not re-scored:
> `result_qwen38-27b-pi-q4xl-mtp-nb.json`, the artifacts, `REPORT.md`, `verdict.md` and every
> number above are as first graded. Verdict unchanged: KEEP `qwen38-27b-pi-q4xl-mtp`, as the
> Verdict section already shows rule 2 picks pi.

### Build delta: pi on v1.1.1 vs the 2026-12-03 pi on v1.1.0

| | 2026-12-03 pi (v1.1.0, port 7121) | pi-nb (v1.1.1, port 7128) |
|---|---:|---:|
| Smoke decode at 163840, shallow | 62.1 t/s | 62.2 t/s |
| Smoke VRAM peak | 23022 MiB | 23024 MiB |
| Coding | 100.0, 75/75 | 99.0, 74/75 |
| Decode (coding) | 69.7 t/s | 70.0 t/s |
| Tc / Ta | 6.4 s / 39.8 s | 6.24 s / 37.3 s |
| AgentWorld | 55.4 | 57.5 |
| VRAM idle / peak | 22886 / 22966 MiB | 22886 / 22968 MiB |

The new build measures the same: speed and VRAM agree to within 1%. The one L4 miss is a
single sampled answer at temperature 0.7 (1 in 75), with the code graded correctly. It is
not evidence of a build regression, and production pi stays on v1.1.0.

## Caveats

- **Thinking classes differ.** pi-nb and the non-thinking arm run with thinking off; the thinking
  arm runs with it on. Tc and Ta are wall time to the finished answer, reasoning included.
- **Context and KV differ.** Qwen4 runs 212992 with q8_0 K/V, no MTP and FA auto. pi runs
  163840 with q4_0 K/V, MTP n2 and FA on. Coding prompts are short (largest context used:
  978 / 1592 / 10601 tokens), so this bench does not exercise long context. The long-context
  evidence is the needle ladder.
- **AgentWorld uses `--gen-temp 0.6` for every arm.** That overrides the Qwen4 recipe (1.0
  thinking / 0.7 non-thinking). The non-thinking arm also has server-side presence penalty 1.5.
- **Sampler labels in REPORT.md come from the registry.** `QWEN4_THINKING` and
  `VIBETHINKER_CODING` share every value (temp 1.0, top-p 0.95, top-k 20), so the first report
  mislabelled the thinking arm. The generator now names a registered model's sampler by its
  registry constant. The run itself used the right values (`config.sampler` in the result
  JSON).
- **Engram page faults.** The Qwen4 arms take about 15K major faults per arm against pi's 613.
  The warm-up kept the cold read out of iteration 1, and MemAvailable at arm end was the same
  for all arms (13.4–14.0 GiB). Long prompts drop MemAvailable by 5–6 GB (smoke). RAMCheck does
  not budget shards 2..N (tracked separately).
- **AgentWorld is directional.** With n = 14 and σ ≈ 28–30, the CIs overlap. Only the thinking
  arm's upper bound (53.7) falls below pi's mean.
- **`reasoning_tokens`** is a re-tokenization of `reasoning_content`, so it is approximate.

## Verdict

**KEEP `qwen38-27b-pi-q4xl-mtp`.** No arm passes all 75 coding levels, so rule 1 applies.
The verdict does not hinge on pi's single miss:

- **Rule 2 would still pick pi.** Neither Qwen4 arm passes, even after the grader fix.
- **On time alone, non-thinking Qwen4 is a tie on coding.** Tc is 5.94 s against 6.24 s
  (−4.8%), inside the ±5% band where the incumbent stays. It is much faster on AgentWorld
  (21.5 s vs 37.3 s), but it scores 12 points lower there (45.4 vs 57.5).
- **Thinking Qwen4 is 4× slower on coding** (25.0 s) and has the lowest AgentWorld score (38.6).

Qwen4-35B-A3B gives about 30% more context (212992 tokens) and 42–50% faster decode in the same
VRAM, but it is less correct on coding and less factual on world-modeling (judge factuality
1.7–1.9 vs 2.6). For a coding agent, pi stays the pick. The full rationale is in
[verdict.md](verdict.md), which `run_bench.sh` also renders into [REPORT.md](REPORT.md).
