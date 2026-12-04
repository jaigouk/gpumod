# Qwen3.8-pi vs Inkling-2-Mini vs Caveling-2-Mini vs qwen36-27b-mtp-q4 (gpumod-hs69.5)

> **Status: SKELETON.** Every `TBD` is filled in after the run. The tables and charts that
> `scripts/run_benchmarks.py` generates are in `REPORT.md`, which `run_bench.sh` rewrites on
> every run. This README is written by hand.
>
> **After the run:** turn `REPORT.md` and `isolation.log` into links, `[REPORT.md](REPORT.md)`
> and `[isolation.log](isolation.log)`. They are plain text for now because
> `mkdocs build --strict` fails on links to files that do not exist yet.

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

- **Build:** llama.cpp v1.1.0 (tag TBD: commit), under `~/bin/llama.cpp-v1.1.0/` for every arm.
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
  - Every event goes to `isolation.log`, which exists after the run.
    Results from a contaminated attempt are renamed to `*.contaminated` and that arm is rerun.

## Results: thinking arms

Rank the thinking arms on quality first. The meaningful axis is coding score plus AgentWorld
score and coverage, with TPS second.

| Arm | Coding ± 95% CI | Decode t/s | Prefill t/s¹ | Draft accept | Output tok | Reasoning tok² | Time to finished answer | AgentWorld | Coverage | n_truncated | VRAM idle / peak MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen36-27b-mtp-q4-b96k | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD/14 | TBD | TBD / TBD |
| inkling2-mini-q4xl-dspark | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD/14 | TBD | TBD / TBD |
| caveling2-mini-nvfp4-dspark | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD/14 | TBD | TBD / TBD |
| inkling2-mini-nvfp4-dspark | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD/14 | TBD | TBD / TBD |

1. Not head-to-head across families (see the caveats on `-ub`).
2. This is a re-tokenization of `reasoning_content` (see the caveats).

VRAM idle is measured after load. VRAM peak is the watchdog maximum, recorded in
`vram_peak.tsv` and `isolation.log`.

## pi: a separate class (thinking off)

`qwen38-27b-pi-q4xl-mtp` emits no `reasoning_content` (checked in hs69.8). Because of that,
it is **not ranked in one winner column against the thinking arms**. It is compared on
**time to finished answer**: wall time per coding task and per AgentWorld sample, set against
the thinking arms' time including reasoning.

| Arm | Coding ± 95% CI | Decode t/s | Time to finished answer | AgentWorld | Coverage | n_truncated | VRAM idle / peak MiB |
|---|---|---|---|---|---|---|---|
| qwen38-27b-pi-q4xl-mtp | TBD | TBD | TBD | TBD | TBD/14 | TBD | TBD / TBD |

TBD: the paragraph on where pi lands against the fastest thinking arm.

## Caveling vs Inkling: reasoning-token ratio

Caveling claims about **−43%** reasoning tokens against Inkling.

| Pair | Suite | Mean reasoning tok (Caveling) | Mean reasoning tok (Inkling) | Ratio | Claim |
|---|---|---|---|---|---|
| caveling2-mini-nvfp4 vs inkling2-mini-nvfp4 (same quant) | coding / AgentWorld | TBD | TBD | TBD | −43% |
| caveling2-mini-nvfp4 vs inkling2-mini-q4xl | coding / AgentWorld | TBD | TBD | TBD | −43% |

The NVFP4 pair is the like-for-like comparison. `n_truncated` must be about 0 for both arms
before the ratio counts; otherwise the cap compresses the gap.

## VRAM peak

| Arm | Idle after load | Watchdog peak | Card total | Min free |
|---|---|---|---|---|
| (one row per arm, from `vram_peak.tsv`) | TBD | TBD | 24564 MiB | TBD |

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

TBD.
