# Hard-suite pilot (suites A + C): pre-registration

Ticket: gpumod-t7rl (E4 of the harder agent-coding benchmark, epic gpumod-zuxw).
Design: [FINDINGS](../../research/20261212_harder_agent_benchmark/FINDINGS.md), Q3, Q4 and E4.
Host: the eGPU host. Date: 2026-12-12.

This file, `protocol.yaml`, `hard_protocol.yaml`, `items_A.json` and `run_window.sh` are
committed before the window starts. **Nothing here changes after the window starts; the only
in-window edit to `hard_protocol.yaml` is the suite C hash pin.**

## Purpose

The pilot measures the paired-difference sd of suite A and suite C between two arms. That sd
sizes the full benchmark (n via `n_paired_ni`) and decides whether suite B (gpumod-evnw) is
worth building. It also records per-family difficulty knobs for suite A. The pilot is not
an adopt/keep decision between the arms.

## Operator rulings (2026-12-12)

- **R-proj.** The projected suite B paired sd is **max(suite A paired sd, suite C paired
  sd)**. Suite B is GO only if that value is <= 0.35. This replaces the groom default
  (suite A sd only).
- **pi arm.** The calibration arm is `qwen38-27b-pi-q4xl-mtp-nb` (the v1.1.1 bench twin on
  :7128, 163840 ctx). It is not the prod rollback preset `qwen38-27b-pi-q4xl-mtp` (v1.1.0,
  :7121, a llama-swap member).
- **R-knob.** Per-family knob decisions are **recorded only**. They are computed from the
  pi arm only (family mean above 0.80 -> harder, below 0.30 -> easier). No family file is
  edited in this epic.
- **Timing.** The pilot runs on 2026-12-12, with no date guard and without waiting for
  gpumod-fibk. The pi arm run is recorded as fibk exposure on gpumod-fibk.

## Arms

Both arms are bench presets on llama.cpp v1.1.1 with `--parallel 1`. Neither is a
llama-swap member.

| Role | REGISTRY / preset id | Port | ctx | Sampler (protocol name) | Suite C tiers |
|---|---|---|---|---|---|
| incumbent | `swift-qwen4-35b-gsq-iq3xxs-xhigh` | 7141 | 262144 | `qwen4_thinking` | 64k, 128k |
| pi (calibration) | `qwen38-27b-pi-q4xl-mtp-nb` | 7128 | 163840 | `non_thinking` | 64k, 128k |

The arms run in this order: pi first, then the incumbent. The sampler sent with every
request is `REGISTRY[arm].sampler.to_dict()`. 200K is not run: pi cannot pair on it, and
the pilot's job is the paired sd.

## Items

| Suite | Items | Seeds | Tiers | max_tokens | timeout_s | Grader | Wall budget per arm |
|---|---|---|---|---|---|---|---|
| A | H1-H5 x variants 0-3 = 20 (`items_A.json`) | 0 | n/a | 32768 | 900 | `fence-v2+multifile-v1` | 20 min |
| C | 10 per tier = 20 (`items_C.json`, sized in-window) | 1000-1009 (64k), 1010-1019 (128k) | 64k, 128k | 8192 | 900 | `int-answer-v1` | 35 min |

- Suite A items run in round-robin order (v0 of H1..H5, then v1, ...). Suite C tiers are
  interleaved. A budget stop therefore stays balanced.
- **Timeouts.** Suite C caps each sub-question at `timeout_s` (900 s). The client
  transport timeout is `timeout_s + 60` s, so the per-call cap fires first. Suite A has no
  per-call cap, so the transport timeout (960 s) bounds each generation. Neither timeout
  is ever below 600 s.
- **Wall budget.** Once an arm's budget for a suite is used up, its remaining items are
  logged `not_run`. Nothing is imputed.
- **Failure split (E1).** A model failure (timeout, no extractable answer) is a scored
  record with `error` set. An infrastructure failure (connection error, a non-JSON 5xx,
  an oracle or item-drift error, a token-count error) writes no record and one runlog row.
  Three connection errors in a row abort that (suite, arm).
- **Minimum pairing.** At least **18** paired items per suite (`verify --min-paired 18`,
  gate W6). If fewer pair, the honest exit is `ABANDON: W6 <reason>`. The threshold is
  never lowered.

## Suite C sizing procedure (the one in-window protocol edit)

1. Start the pi arm (the tighter ctx, 163840). Before any scored request, size every
   suite C item with `ServerTokenCounter` against pi's `/tokenize`:
   `harness items --suite C --tiers 64k,128k --per-tier 10 --first-seed 1000 --counter server --base-url http://127.0.0.1:7128`.
2. Pin the resulting hash into `hard_protocol.yaml` with `harness pin --suite C`. This
   only replaces the all-zero placeholder line, and only once.
3. Both arms then run the identical frozen `items_C.json`. The incumbent's token count for
   the same prompt is recorded per call (`q<k>_prompt_tokens`). It is never used to
   re-size: 128K +- 10% plus 8192 fits both ctx values.

## Summary constants (`gpumod.benchmarks.hard.pilot`)

| Constant | Value |
|---|---|
| `NI_MARGIN` | 0.10 |
| `ALPHA_ONE_SIDED` | 0.05 |
| `POWER` | 0.80 |
| `B_SD_THRESHOLD` | 0.35 |
| `B_SD_SOURCES` | ("A", "C") |
| `KNOB_HIGH` | 0.80 |
| `KNOB_LOW` | 0.30 |

- Paired difference = pi score - incumbent score over the keys both arms scored. Missing
  keys are counted and never imputed (`stats.paired_diff`).
- s/item = the mean `duration_s` of an arm's records. n required =
  `n_paired_ni(sd, NI_MARGIN, alpha_one_sided=ALPHA_ONE_SIDED, power=POWER)`. Wall per
  arm = n required x s/item / 60.

**B rule (verbatim, `pilot.B_RULE_TEXT`):** Suite B (gpumod-evnw) is GO only if the
projected suite B paired sd, max(suite A paired sd, suite C paired sd), is <= 0.35;
otherwise (including when either sd is missing) it is NO-GO.

**Knob rule (verbatim, `pilot.KNOB_RULE_TEXT`):** Per suite A family, from the pi arm only:
family mean > 0.80 -> harder, < 0.30 -> easier, otherwise keep. Recorded only; no family
file is edited.

The incumbent's per-family means are reported (FINDINGS E4) but never feed the knob action
(FINDINGS Q1: do not calibrate on the incumbent).

## Isolation and the Xid stop (`run_window.sh`)

- Before the window, the LAN apps and the daily GPU agents are stopped by the operator.
  The script refuses to mutate anything without `ACK_CLIENTS_OFF=1`, and the RUN_BEGIN
  line records the ack and the kernel Xid baseline.
- A `RefuseManualStart` drop-in goes on llama-swap and both of its members
  (`gpumod-llama-swap`, `swift-qwen4-35b-gsq-iq3xxs-xhigh-code`, `qwen38-27b-pi-q4xl-mtp`).
  llama-swap is stopped, then `gpumod mode switch blank` runs. No compute PID may remain
  on the GPU after blank. The eGPU link-integrity check must PASS.
- Per arm: `gpumod preflight all --service-id`, then `gpumod service start`, `/health`, the
  `engine_argv` check (`--parallel 1`, port, ctx, `--host 127.0.0.1`), and one warmup
  request (excluded from results).
- A watchdog runs for the whole arm. A foreign compute PID logs `CONTAMINATION`. A kernel
  Xid delta over the baseline stops the arm unit. A synchronous Xid check also runs after
  every step. **Any Xid aborts the window. There is no retry, and the exposure is recorded
  on gpumod-fibk.**
- Restore (trap, always): stop the arm, remove the drop-ins, run `gpumod mode switch code`,
  restart llama-swap if it was active, then log the member :7145 and LAN :7140 `/health`.

## Outputs (written by the window, not pre-registered)

`items_C.json`, `isolation.log`, `run.log`, `host_events.jsonl`, `launch_checks.jsonl`,
`vram_peak.tsv`, `hard/` (E1 layout: `hard_<suite>_<arm>.json`, `runlog_<suite>_<arm>.jsonl`,
`artifacts/<arm>/`), `summary.json`, `summary.md` and `README.md`.
