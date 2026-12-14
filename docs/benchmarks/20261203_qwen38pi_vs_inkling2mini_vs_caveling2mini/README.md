# Qwen3.8-pi vs Inkling-2-Mini vs Caveling-2-Mini vs Qwen3.6-27B-MTP — coding + AgentWorldBench (RTX 4090, 2026-12-03)

The tables and charts that `scripts/run_benchmarks.py` generates are in
[REPORT.md](REPORT.md), which `run_bench.sh` rewrites (`REPORT_ONLY=1` regenerates it from the
committed result JSONs without the GPU). This README is written by hand. Every number in it
comes from a committed file in this directory: the `result_*.json` files,
[vram_peak.tsv](vram_peak.tsv) and `smoke/`. The run's `isolation.log` is cited
below but kept off-repo (`*.log` is gitignored).

**The models**

- **pi** (`qwen38-27b-pi-q4xl-mtp`) — dense Qwen3.8-27B (thinking off) in Unsloth's 4-bit
  GGUF ([unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) + the
  0.3 GiB pi LoRA adapter trained for the pi.dev coding agent
  ([harness-hub/Qwen3.8-27B-pi-adapted-GGUF](https://huggingface.co/harness-hub/Qwen3.8-27B-pi-adapted-GGUF))
  + an MTP draft head (unsloth repo). This is the arm the comparison crowns.
- **Qwen3.6-27B-MTP** (`qwen36-27b-mtp-q4-b96k`) — the previous incumbent: dense Qwen3.6-27B
  with MTP, thinking on, in Unsloth's 4-bit GGUF
  ([unsloth/Qwen3.6-27B-MTP-GGUF](https://huggingface.co/unsloth/Qwen3.6-27B-MTP-GGUF)).
- **Inkling-2-Mini** (`inkling2-mini-*`) — a 26B looped-MoE thinking model (two builds tested:
  Unsloth's 4-bit [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)
  and ggml-org's NVFP4 [ggml-org/Inkling-2-Mini-GGUF](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF)),
  run with speculative drafting ("dspark").
- **Caveling-2-Mini** (`caveling2-mini-nvfp4-dspark`) — same looped-MoE family, NVFP4 build
  ([caveman-so/caveling-2-mini-GGUF](https://huggingface.co/caveman-so/caveling-2-mini-GGUF)).

**Arms** (run in this order on the eGPU host: RTX 4090 24 GB, PCIe Gen1, llama.cpp v1.1.0):

| # | Arm (service id = registry key) | Port | Class |
|---|---|---|---|
| 1 | `qwen36-27b-mtp-q4-b96k` (the incumbent twin) | 7125 | thinking |
| 2 | `qwen38-27b-pi-q4xl-mtp` | 7121 | **thinking off (separate class)** |
| 3 | `inkling2-mini-q4xl-dspark` | 7122 | thinking |
| 4 | `caveling2-mini-nvfp4-dspark` | 7123 | thinking |
| 5 | `inkling2-mini-nvfp4-dspark` (NVFP4 control, optional) | 7124 | thinking |

## Max context per arm: does it fit 256K?

These settings were adopted by gpumod-hs69.30 (256K probe: q4_0 KV plus a smaller `-ub`).
They live in the presets, and `run_bench.sh` passes no ctx or KV flags. Arms can end up at
**different KV precisions**, so read every result next to this table.

| Arm | Adopted ctx | KV K / V | `-ub` | Drafter n-max | Fits 256K? | Free MiB after needle | Decode t/s shallow / depth 0.9 |
|---|---|---|---|---|---|---|---|
| qwen36-27b-mtp-q4-b96k | 196608 | q4_0 / q4_0 (MTP KV q8_0) | 512 (default) | MTP n2 | no (229376: 66 MiB free) | 980 | 71.8 / 34.7 |
| qwen38-27b-pi-q4xl-mtp | 163840 | q4_0 / q4_0 (MTP KV q8_0) | 512 (default) | MTP n2 | no (196608: 184 MiB free) | 1060 | 62.1 / 33.5 |
| inkling2-mini-q4xl-dspark | 262144 | q4_0 / q4_0 (drafter f16) | 32 | dspark n2 | **yes** | 1482 | 75.0 / 29.4 |
| caveling2-mini-nvfp4-dspark | 98304 (kept hs69.8) | q8_0 / q8_0 (drafter f16) | 128 | dspark n5 | fits, but decode at 256K is 75.8 at n5 (83% of 91.2) and 58.2 at n2 (64%, hs69.32) ✗ | — | 91.2 at 98K / — |
| inkling2-mini-nvfp4-dspark | 98304 (kept hs69.8, matched with Caveling) | q8_0 / q8_0 (drafter f16) | 128 | dspark n2 | fits, only 1 of 3 needles run (hs69.32 skipped the rest: Caveling failed, the pair stays matched) | — | 75.9 at 98K / — |

Source: the hs69.30 write-up and its hs69.32 addendum, [smoke/hs69_9b_256k.md](smoke/hs69_9b_256k.md). Decode t/s is
measured at the adopted config unless marked; the drafter KV is f16 unless `-ctkd/-ctvd` is set.
The q8_0 98K baseline is in [smoke/hs69_8_smoke.md](smoke/hs69_8_smoke.md).

## Setup

- **Build:** llama.cpp v1.1.0 (tag `v1.1.0` = b12774, commit `1715275`, per
  [smoke/ladder.md](smoke/ladder.md)), under `~/bin/llama.cpp-v1.1.0/` for every arm.
  The global `llama-server` is not used.
- **Model files:** sha256 checks against the HF LFS oids are in
  [smoke/hashes.md](smoke/hashes.md).
- **Context ladder:** [smoke/ladder.md](smoke/ladder.md), [smoke/hs69_8_smoke.md](smoke/hs69_8_smoke.md),
  and the hs69.30 256K probe (see above).
- **Drafter (MTP / dspark) decisions** (from hs69.8):
  - pi keeps MTP: ×1.68 decode, acceptance 0.75.
  - Inkling Q4_K_XL and Inkling NVFP4 run dspark n2.
  - Caveling runs dspark n5. Its lead over n2 is marginal (+5%), measured at temp 0.
- **Host:** about 28.6 GB usable RAM. The iGPU embedding and reranking sidecars are stopped
  by `mode switch blank` for the whole run.

## Method

The driver is [run_bench.sh](run_bench.sh). It is resumable, and `DRY_RUN=1` prints every
command without running it.

- **Coding (L1–L5):** `scripts/run_qwen36_benchmark.py --iterations 15 --max-tokens 32768`.
- **AgentWorldBench:** `scripts/run_agentworld_benchmark.py --sample 2 --gen-max-tokens 32768
  --gen-temp 0.6 --judge-model opus`, with the judge being `claude -p`.
- **Isolation:**
  - The prod unit `qwen38-27b-q4xl-mtp` is blocked by a runtime drop-in
    (`RefuseManualStart=yes`). A refused-start check runs, and a trap removes the drop-in on
    exit.
  - The router's qwen38 leg is off and the daily GPU agents are stopped.
  - `mode switch blank` runs first, then the script asserts the sidecars are inactive.
  - The eGPU link-integrity DMA check must PASS (0 bad bytes).
  - A watchdog checks every 30 s that the only `nvidia-smi` compute apps are the arm's
    MainPID or its descendants. It also tracks peak `memory.used`.
  - Every event goes to `isolation.log` (off-repo). Results from a contaminated attempt
    are renamed to `*.contaminated` and that arm is rerun.
  - **Outcome:** `isolation.log` has **0 CONTAMINATION lines**, so every kept arm ran alone
    on the card. All five arms ran once (no rerun); the prod unit restored with `/health` OK.

## Scoring fix (coding)

The first pass graded the Inkling-family arms' coding wrong: their final code comes unfenced
in `content`, and the grader scored reasoning + content (SyntaxError, or a draft fence from
the reasoning). The fix is **gpumod-hs69.33** (content wins when it is fenced or parses as
Python). The saved responses were then re-scored in place by the tool from **gpumod-hs69.34**
(`scripts/rescore_coding_artifacts.py`); the generations are unchanged. Each result JSON
carries a `rescore` block with the previous scores and the flip counts (its `ticket` field
names hs69.33, the fix). The original files are in git history.

| Arm | Coding mean, original | Coding mean, re-scored | fail→pass | pass→fail |
|---|---:|---:|---:|---:|
| qwen36-27b-mtp-q4-b96k | 96.0 | 96.0 | 0 | 0 |
| qwen38-27b-pi-q4xl-mtp | 100.0 | 100.0 | 0 | 0 |
| inkling2-mini-q4xl-dspark | 73.7 | 98.3 | 22 | 0 |
| caveling2-mini-nvfp4-dspark | 41.7 | 98.3 | 43 | 0 |
| inkling2-mini-nvfp4-dspark | 57.3 | 100.0 | 34 | 0 |

> **Erratum (gpumod-ckpk, fence-v2, 2026-12-12):** `qwen36-27b-mtp-q4-b96k/iter_01/L4` was
> graded on an earlier draft fence. The fence-v2 rule (last self-contained answer fence,
> gpumod-n40t.4) grades the final answer, which passes. This is a separate fix from the hs69.33
> re-score above. Under fence-v2: L4 14/15 → 15/15. Under the current grader other levels of this
> arm may also differ, so no arm total is restated here. Stored results are not re-scored:
> `result_qwen36-27b-mtp-q4-b96k.json`, the artifacts, `REPORT.md`, `verdict.md` and every number
> on this page are as first graded. Verdict unchanged: the verdict below does not rest on this
> arm's single L4 level.
>
> **Erratum (gpumod-eig8, 2026-12-14):** `qwen36-27b-mtp-q4-b96k/iter_11/L1` was stored as a
> fail by the gpumod-hs69.34 re-score above. It is a grader-fix row (gpumod-a7v7, the
> longest-parsing-fence fix, landed after that re-score): both the fence-v1 and fence-v2
> graders pass it, re-validated under Python 3.13 on 2026-12-14. Corrected: L1 14/15 → 15/15
> and this arm's coding mean 96.0 → 97.7. This closes the gpumod-ckpk erratum above, which
> restated no arm total. Stored results are not re-scored; every other number on this page is
> as first graded. Verdict unchanged: coding is saturated and the pick rests on time to a
> finished answer, not on this arm's coding mean.

The 95% CI is mean ± t·s/√n over the 15 iteration scores and is not clipped at the 100-point
maximum, so an upper bound can exceed 100 (101.9 for two arms below).

## Results: thinking arms

Rank the thinking arms on quality first. The meaningful axis is coding score plus AgentWorld
score and coverage, with TPS second.

| Arm | Coding ± 95% CI | Decode t/s | Prefill t/s¹ | Draft accept | Output tok | Reasoning tok² | Time to finished answer | AgentWorld | Coverage | n_truncated | VRAM idle / peak MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen36-27b-mtp-q4-b96k | 96.0 [91.1, 100.9] | 76.1 | 464.7 | 79.8% | 7505 | 7180 | 104.0 s / 60.9 s | 56.4 | 14/14 | 0 | 23008 / 23080 |
| inkling2-mini-q4xl-dspark | 98.3 [94.8, 101.9] | 71.3 | 501.9 | 63.1% | 3025 | 2573 | 44.5 s / 158.1 s | 44.3 | 14/14 | **2** | 22418 / 22598 |
| caveling2-mini-nvfp4-dspark | 98.3 [94.8, 101.9] | 68.4 | 674.6 | 40.4% | 1402 | 1008 | 21.6 s / 80.2 s | 49.6 | 14/14 | 0 | 22698 / 22880 |
| inkling2-mini-nvfp4-dspark | 100.0 [100.0, 100.0] | 69.4 | 692.7 | 60.8% | 3419 | 2973 | 51.5 s / 109.2 s | 48.6 | 14/14 | 0 | 22206 / 22396 |

1. Not head-to-head across families (see the caveats on `-ub`).
2. This is a re-tokenization of `reasoning_content` (see the caveats).

Column sources (coding = all 75 levels per arm in `result_<arm>.json`; AgentWorld =
`result_agentworld_<arm>.json`):

- **Decode t/s:** coding `summary.tps.mean`. **Prefill t/s:** Σ`prompt_tokens` / Σ`prompt_ms`.
  **Draft accept:** Σ`draft_n_accepted` / Σ`draft_n`.
- **Output tok** and **Reasoning tok:** mean per coding level (`generated_tokens`,
  `reasoning_tokens`).
- **Time to finished answer:** mean coding-level `duration_seconds` / mean AgentWorld
  `gen_seconds` per sample.
- **AgentWorld, Coverage, n_truncated:** `summary.overall.mean`, `n_scored`/14, `n_truncated`.
- **VRAM idle / peak:** [vram_peak.tsv](vram_peak.tsv) (idle right after load, watchdog peak).
  REPORT.md's "VRAM idle" column is a different counter (the runner's per-iteration
  `vram_idle_mb`), so it reads 65–166 MiB higher.

## pi: a separate class (thinking off)

`qwen38-27b-pi-q4xl-mtp` emits no `reasoning_content` (checked in hs69.8). Because of that,
it is **not ranked in one winner column against the thinking arms**. It is compared on
**time to finished answer**: wall time per coding task and per AgentWorld sample, set against
the thinking arms' time including reasoning.

| Arm | Coding ± 95% CI | Decode t/s | Time to finished answer | AgentWorld | Coverage | n_truncated | VRAM idle / peak MiB |
|---|---|---|---|---|---|---|---|
| qwen38-27b-pi-q4xl-mtp | 100.0 [100.0, 100.0] | 69.7 | 6.4 s / 39.8 s | 55.4 | 14/14 | 0 | 22886 / 22966 |

Time to finished answer is mean coding-level `duration_seconds` / mean AgentWorld
`gen_seconds`, as above. pi answers a coding task in **6.4 s** on average, against **21.6 s**
for the fastest thinking arm on coding (Caveling), about 3.4× faster, and it passes every
level (100.0). On AgentWorld it takes **39.8 s** per sample, against **60.9 s** for the
fastest thinking arm there (qwen36), and scores 55.4 against qwen36's 56.4. Its mean output
is 342 tokens per coding level (no `reasoning_content`).

## Caveling vs Inkling: reasoning-token ratio

The publisher's model card claims about **−43%** reasoning tokens for Caveling against
Inkling (noted in `presets/llm/caveling2-mini-nvfp4-dspark.yaml`).

| Pair | Suite | Mean reasoning tok (Caveling) | Mean reasoning tok (Inkling) | Ratio | Claim |
|---|---|---|---|---|---|
| caveling2-mini-nvfp4 vs inkling2-mini-nvfp4 (same quant) | coding | 1008 | 2973 | 0.34 (−66.1%) | −43% |
| caveling2-mini-nvfp4 vs inkling2-mini-nvfp4 (same quant) | AgentWorld | 1271 | 2898 | 0.44 (−56.2%) | −43% |
| caveling2-mini-nvfp4 vs inkling2-mini-q4xl | coding | 1008 | 2573 | 0.39 (−60.8%) | −43% |
| caveling2-mini-nvfp4 vs inkling2-mini-q4xl | AgentWorld | 1271 | 5244 | 0.24 (−75.8%)³ | −43% |

Means per coding level (75 per arm) and per AgentWorld sample (14 per arm), from
`reasoning_tokens` in the result JSONs. The NVFP4 pair is the like-for-like comparison. Both
NVFP4 arms have `n_truncated` 0, so that ratio counts: on this bench Caveling uses more
than the claimed 43% fewer reasoning tokens than Inkling, on both suites, at the same coding
score range (98.3 vs 100.0). These are point estimates with no CI, and the run conditions
differ from the publisher's.

3. Does not count: inkling2-mini-q4xl-dspark has `n_truncated` 2 on AgentWorld, and the cap
   distorts its mean.

## VRAM peak

| Arm | Idle after load | Watchdog peak | Card total | Min free |
|---|---|---|---|---|
| qwen36-27b-mtp-q4-b96k | 23008 MiB | 23080 MiB | 24564 MiB | 1484 MiB |
| qwen38-27b-pi-q4xl-mtp | 22886 MiB | 22966 MiB | 24564 MiB | 1598 MiB |
| inkling2-mini-q4xl-dspark | 22418 MiB | 22598 MiB | 24564 MiB | 1966 MiB |
| caveling2-mini-nvfp4-dspark | 22698 MiB | 22880 MiB | 24564 MiB | 1684 MiB |
| inkling2-mini-nvfp4-dspark | 22206 MiB | 22396 MiB | 24564 MiB | 2168 MiB |

From [vram_peak.tsv](vram_peak.tsv). Min free = card total − watchdog peak. The watchdog
samples every 30 s, so a shorter spike can be missed.

## Caveats

- **pi is a separate class (thinking off).** It is compared on time to finished answer, not
  ranked against the thinking arms. pi is also a LoRA on a **Q4 base**, while it was trained
  on BF16.
- **Prefill is not head-to-head.** The Inkling family runs a smaller `-ub` (128 at 98K for
  Caveling and the NVFP4 control, 32 at 256K for Inkling Q4_K_XL) because its prompt-processing compute buffer grows with
  ctx × ubatch. The Qwen arms run the default 512.
- **KV type and ctx differ per arm.** Both come from hs69.30 (see the top table). q4_0 KV
  can cost answer quality. The needle test proves retrieval, not quality, and only this bench
  measures quality.
- **Inkling-family `reasoning_effort` is 0.9 (`high`).** That is the template default; the
  runner does not pass it, and all three Inkling-family GGUFs share one chat template.
- **AgentWorld uses `--gen-temp 0.6` for every arm.** That is not Inkling's recommended 1.0.
  The coding suite uses each model's registry sampler.
- **`reasoning_tokens` is a re-tokenization of `reasoning_content`.** On llama-server it is
  approximate: it excludes think-tag tokens, and the tokenizers differ across arms.
- **AgentWorld scores are not comparable with older bench dirs.** This run uses
  `--gen-max-tokens 32768` (gpumod-8d9n), while the older dirs (for example 20260720 and
  20260729) ran at 2048, which truncates thinking arms. Per-arm `n_truncated` is reported
  above.
- **NVFP4 on Ada.** The RTX 4090 has no native FP4, so NVFP4 arms run through a non-native
  path. The NVFP4 control isolates quant from model.
- **Drafter n-max is tuned per arm** (n2 / n2 / n5). Caveling's n5 was picked at temp 0,
  while the bench samples at higher temperature, where acceptance drops.

## Verdict

**Pick for the pi.dev coding agent: `qwen38-27b-pi-q4xl-mtp`.** It is the only arm that scores
100.0 on coding (every level 15/15) while answering fastest: 6.4 s per coding task and 39.8 s per
AgentWorld sample, against 21.6 s and 60.9 s for the fastest thinking arms. Its AgentWorld score
(55.4) is within 1.0 of the best arm and well inside that arm's CI. The pick rests on time to a
correct answer, not on a quality gap, because coding is saturated and AgentWorld is directional
(details below). The full rationale is in [verdict.md](verdict.md), which `run_bench.sh` also
renders into [REPORT.md](REPORT.md). Next challenger: Qwen4-35B-A3B (gpumod-q545).

- **Coding does not separate the arms after the scoring fix.** Every arm scores 96.0–100.0,
  and the CIs overlap. L1–L5 is saturated for this field.
- **AgentWorld is directional only.** The point estimates favour the incumbent twin
  qwen36-27b-mtp-q4 (56.4) over Caveling (49.6), Inkling NVFP4 (48.6) and Inkling Q4_K_XL
  (44.3, with 2 truncated samples). But with n = 14 samples per arm (σ 26–33 for these four
  arms) the 95% CIs overlap widely: qwen36 [38.7, 74.2], Caveling [34.6, 64.7], Inkling NVFP4
  [32.5, 64.7], Inkling Q4_K_XL [25.2, 63.3] (t-interval, df 13, over `score_0_100` in each
  `result_agentworld_*.json`).
- **Caveling is the cheapest thinking arm on coding.** It has the fewest coding reasoning
  tokens and the shortest coding time to answer (21.6 s vs 104.0 s for the incumbent twin),
  at a coding score of 98.3. On AgentWorld it takes 80.2 s per sample against the incumbent
  twin's 60.9 s.
- **pi (thinking off) is the fastest to a finished answer** on both suites, with 100.0 coding
  and 55.4 AgentWorld, 1.0 below the incumbent twin's 56.4. It is a separate class, not
  ranked against the thinking arms.
- **No arm is shown to beat the incumbent twin on quality.** The Inkling family's advantage
  is coding time to answer and coding reasoning tokens. It does not hold on AgentWorld or
  decode: the incumbent twin has the fastest decode (76.1 t/s vs 71.3 / 68.4 / 69.4) and the
  fastest AgentWorld time to answer among the thinking arms (60.9 s vs 80.2 / 109.2 /
  158.1 s), and only Caveling uses fewer AgentWorld reasoning tokens than it (1271 vs 1582;
  both Inkling arms use more, 2898 and 5244).
