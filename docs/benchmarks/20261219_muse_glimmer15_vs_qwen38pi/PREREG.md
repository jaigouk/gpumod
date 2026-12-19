# PREREG — Muse-Glimmer-1.5-30B (UD-Q4_K_XL) screen vs qwen38-27b-pi-q4xl-mtp

Ticket: gpumod-9gci (spike). Committed **before** the first result artifact
(download lives outside the repo; commit order is provable in git history).
Author: pi agent session, 2026-12-19. Thresholds below are **frozen**: they do not
change after numbers are seen. Any post-hoc change must be an erratum in verdict.md
that re-runs nothing silently.

## Research question

Should the coding-agent model `qwen38-27b-pi-q4xl-mtp` (pi — KEEP winner of
`20261204_qwen4_35b_a3b_vs_qwen38pi` and `20261205_qwen4_retune_vs_qwen38pi`) be
replaced by `unsloth/Muse-Glimmer-1.5-30B-GGUF` **UD-Q4_K_XL** on the eGPU-host
RTX 4090 (24 GB, PCIe Gen1, llama.cpp v1.1.1)?

## Arms

| Arm | Registry id | Port | Weights | Reasoning effort | Sampler |
|---|---|---|---|---|---|
| MG xhigh | `mg15-q4xl-xhigh` | 7143 | Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf | `xhigh` (server-side `--chat-template-kwargs`) | `muse_default` |
| MG low | `mg15-q4xl-low` | 7146 | same weights | `low` (server-side) | `muse_default` |

- `muse_default` = Meta's published sampling defaults for Muse-Glimmer-1.5:
  temperature 1.0, top_p 0.95, top_k 64, min_p 0.0, presence_penalty 0.0,
  repetition_penalty 1.0.
- Baseline **is not re-served**: pi's numbers are read from the stored
  `20261205_qwen4_retune_vs_qwen38pi/screen/result_qwen38-27b-pi-q4xl-mtp-nb.json`
  (coding) and `result_agentworld_qwen38-27b-pi-q4xl-mtp-nb.json` (AgentWorld).
- Baseline erratum note (gpumod-ckpk): the stored pi screen graded 24/25 levels with
  a known extractor artefact (really 25/25 under fence-v2). Stored results are never
  re-scored in place; the erratum is annotated in verdict.md.
- Text-only serving: no mmproj. Vision, video, 1M context and DFlash-2 speculative
  decoding are out of scope for this screen (follow-up material only).

## Protocol (unchanged from 20261205 screen)

- Coding: L1–L5 job-queue suite, 5 iterations per arm (25 levels), max tokens 32768,
  grader = current fence-v2 extractor (`scripts/run_qwen36_benchmark.py`).
- AgentWorld: `--sample 2` (14 scored), each arm's own `--sampler muse_default`,
  judge `claude -p --model opus`, max tokens 32768
  (`scripts/run_agentworld_benchmark.py`).
- Serving context: target 131072 (q8_0 K/V), smallest E2-compliant fallback 65536 —
  chosen per-arm in the smoke stage and recorded in the preset + REPORT.
- Isolation: eGPU link-integrity byte-compare PASS (0 bad bytes) before any GPU
  work; abort if `/run/egpu-link-unsafe` exists; mode blank + prod-service block
  (RefuseManualStart drop-in with refused-start check) + per-arm contamination
  watchdog + restore of the pre-run state; one GPU owner at a time. Reused from
  `20261205_qwen4_retune_vs_qwen38pi/screen/run_screen.sh`.

## Baseline (stored, deciding numbers)

- AgentWorld AW(pi) = **47.5** (n = 14) from
  `20261205_qwen4_retune_vs_qwen38pi/screen/result_agentworld_qwen38-27b-pi-q4xl-mtp-nb.json`
  (`summary.overall.mean`). **AgentWorld bar = 47.5 − 10 = 37.5.**
- Coding pi = mean **97.0**, 24/25 levels stored (erratum: 25/25 under fence-v2).
- Protocol caveat, stated up front: the stored AW score is pi's own
  `non_thinking` recipe; the new arms run Meta-default sampling. AgentWorld is
  protocol-sensitive (pi scored 57.5 under q545's `--gen-temp 0.6` in 20261204).
  The 10-point margin exists to absorb that mismatch; the deciding bar stays 37.5.

## Decision rule (mechanical, applied by verdict.md)

An MG arm is **screen-eligible** iff all three hold:

- **R1:** 25/25 coding levels pass (min total score 100 across all 25 levels;
  a single failed level fails R1 — same all-or-nothing rule as 20261205 C4).
- **R2:** AgentWorld mean ≥ **37.5**.
- **R3 (fit):** served ctx ≥ 131072 (or 65536 with a written justification in the
  smoke stage), needles found at depth 0.1/0.5/0.9 at that ctx, and VRAM peak leaves
  ≥ 1000 MiB free on the 24564 MiB card.

Verdict:

- **≥ 1 eligible arm** → `ADOPT-candidate`: the eligible arm with the highest coding
  mean (ties → higher AgentWorld mean → faster Tc) is promoted; a final-run
  follow-up ticket (C6b-style, 15 iterations, paired AgentWorld, Holm correction)
  is filed. The screen never flips production on its own.
- **0 eligible arms** → `KEEP qwen38-27b-pi-q4xl-mtp` and the final run is skipped
  (futility stop, same pre-registered outcome as `gpumod-bqt2.4`).
- **Launch/template failure** (llama.cpp v1.1.1 cannot serve the Muse-Glimmer chat
  template or reasoning_effort kwarg) → `no-go-for-now`, evidence = launch log,
  follow-up ticket for runtime support.

## Abort / contamination

Per-arm Xid delta > 0 → stop the arm, record on gpumod-fibk (known nvdriver fault),
do not retry blindly. Foreign compute PID → CONTAMINATION → that arm's results are
renamed `*.contaminated` and re-run after the consumer is removed.
MemAvailable < 2 GiB → stop the arm.

## Deliverables (report dir)

`README.md`, `REPORT.md`, `verdict.md` (rule applied verbatim), one
`result_*.json` + `result_agentworld_*.json` per arm, `charts/` from committed
JSONs (all arms + stored baseline), `smoke/`, `isolation.log`, `vram_peak.tsv`,
`run.log`. PII gate (`scripts/check-pii.sh`) on the staged dir before commit.

Timebox: 2 days wall-clock (gpumod-9gci).
